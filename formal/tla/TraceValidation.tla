--------------------------- MODULE TraceValidation ---------------------------
(***************************************************************************)
(* TLA+ Trace Validator for real Python ``market_frictions`` executions.   *)
(*                                                                         *)
(* ``TraceData`` is generated per run by ``validate_traces.py`` from an    *)
(* actual ``PortfolioOptimizationImpactEnv`` trajectory + its declared     *)
(* panel/profile inputs, using safe 32-bit fixed-point scaling (Scale and  *)
(* PriceMult selected by preflight range checks).                          *)
(*                                                                         *)
(* Note on abstraction: this module checks an execution-trace abstraction  *)
(* of ``MarketFrictions.tla`` with variable per-asset prices and external  *)
(* fills; it does not instantiate ``MarketFrictions.tla`` directly.        *)
(*                                                                         *)
(* Non-circular checks enforced by TLC on every step:                      *)
(*   1. Chronology (val_day, exec_day) from declared UsesNextOpen.         *)
(*   2. Exact integer holdings transition from signed fill deltas.         *)
(*   3. Independent buy/sell notionals derived from per-asset fills and    *)
(*      execution prices, and independent NAV from authoritative panel     *)
(*      close prices.                                                      *)
(*   4. Independent dividend entitlement from authoritative panel dividend *)
(*      rates (pre-fill holdings for next-open, post-fill for F0).         *)
(*   5. Independent raw cash conservation and non-negative clamp shortfall.*)
(*   6. Independent tagged dividend-cash & reinvestment budget/spend.      *)
(*   7. Independent settlement queue transition (dates from InitCycle /    *)
(*      T1Ord, amounts from independently derived sell-side costs) and     *)
(*      buy-notional affordability against settled cash.                   *)
(***************************************************************************)
EXTENDS Integers, Sequences, TraceData

VARIABLES
    idx,          \* 1-based position in Trace (1 = reset state)
    day,          \* Current bar index
    lastExecDay,  \* Execution bar ordinal of most recent step (-1 initially)
    cash,         \* Observed cash balance (scaled integer units)
    holdings,     \* Tuple of exact integer asset share counts
    pending,      \* Shadow settlement queue maintained independently by TLA+
    divCash,      \* Shadow tagged dividend cash maintained independently by TLA+
    cumQueued,    \* Ghost: cumulative net sell proceeds queued
    cumMatured,   \* Ghost: cumulative matured proceeds
    lastShortfall \* Observed cash_shortfall on most recent step

vars == <<idx, day, lastExecDay, cash, holdings, pending, divCash,
          cumQueued, cumMatured, lastShortfall>>

Abs(x) == IF x >= 0 THEN x ELSE -x
Max0(x) == IF x > 0 THEN x ELSE 0
Min2(x, y) == IF x <= y THEN x ELSE y

RECURSIVE SumAmounts(_)
SumAmounts(s) ==
    IF Len(s) = 0 THEN 0
    ELSE Head(s).amount + SumAmounts(Tail(s))

InTransit(q) == SumAmounts(q)

RECURSIVE DotSub(_, _, _)
DotSub(qs, ps, i) ==
    IF i > Len(qs) THEN 0
    ELSE ((qs[i] * ps[i]) \div PriceMult) + DotSub(qs, ps, i + 1)

RECURSIVE BuyNotionalSub(_, _, _)
BuyNotionalSub(ds, ps, i) ==
    IF i > Len(ds) THEN 0
    ELSE (IF ds[i] > 0 THEN (ds[i] * ps[i]) \div PriceMult ELSE 0)
         + BuyNotionalSub(ds, ps, i + 1)

RECURSIVE SellNotionalSub(_, _, _)
SellNotionalSub(ds, ps, i) ==
    IF i > Len(ds) THEN 0
    ELSE (IF ds[i] < 0 THEN ((-ds[i]) * ps[i]) \div PriceMult ELSE 0)
         + SellNotionalSub(ds, ps, i + 1)

RECURSIVE SumAbsSeq(_, _)
SumAbsSeq(s, i) ==
    IF i > Len(s) THEN 0
    ELSE Abs(s[i]) + SumAbsSeq(s, i + 1)

ProdTol(qSeq) ==
    Tol + (SumAbsSeq(qSeq, 1) \div (2 * PriceMult)) + NumAssets

CycleFor(d) == IF d >= T1Ord THEN 1 ELSE InitCycle

RECURSIVE AllDueMature(_, _)
AllDueMature(q, today) ==
    IF Len(q) = 0 THEN [rem |-> <<>>, matured |-> 0]
    ELSE LET h == Head(q)
             rest == AllDueMature(Tail(q), today)
         IN IF h.settle_day <= today
            THEN [rem |-> rest.rem, matured |-> h.amount + rest.matured]
            ELSE [rem |-> <<h>> \o rest.rem, matured |-> rest.matured]

QueuesMatch(q1, q2, qTol) ==
    /\ Len(q1) = Len(q2)
    /\ \A i \in 1..Len(q1):
         /\ q1[i].settle_day = q2[i].settle_day
         /\ Abs(q1[i].amount - q2[i].amount) <= qTol

\* ── Initial state bound to Trace[1] ──────────────────────────────────────

Init ==
    LET r0 == Trace[1]
        initEquity == DotSub(r0.holdings, r0.base_close_prices, 1)
    IN
    /\ Len(Trace) = ExpectedSteps + 1
    /\ idx = 1
    /\ day = r0.day
    /\ lastExecDay = -1
    /\ cash = r0.cash
    /\ holdings = r0.holdings
    /\ pending = r0.pending_post
    /\ divCash = r0.div_cash
    /\ cumQueued = InTransit(r0.pending_post)
    /\ cumMatured = 0
    /\ lastShortfall = 0
    /\ r0.day = 0
    /\ r0.cash >= 0
    /\ r0.div_cash >= 0
    /\ Len(r0.holdings) = NumAssets
    /\ Len(r0.base_close_prices) = NumAssets
    /\ Abs(r0.nav - (r0.cash + initEquity)) <= ProdTol(r0.holdings)
    /\ Abs(r0.in_transit_post - InTransit(r0.pending_post)) <= Tol

\* ── Single observed step transition ──────────────────────────────────────

TraceStep ==
    /\ idx < Len(Trace)
    /\ LET r == Trace[idx + 1]
           expectedValDay == day + 1
           expectedExecDay == IF UsesNextOpen THEN day + 1 ELSE day
           \* Authoritative per-asset notionals & close equity
           expBuy == BuyNotionalSub(r.signed_delta, r.exec_prices, 1)
           expSell == SellNotionalSub(r.signed_delta, r.exec_prices, 1)
           expEquity == DotSub(r.holdings, r.base_close_prices, 1)
           \* Authoritative dividend entitlement from panel dividend rates
           divHoldings == IF UsesNextOpen THEN holdings ELSE r.holdings
           expDiv == DotSub(divHoldings, r.div_rates, 1)
           preDiv == IF UsesNextOpen THEN expDiv ELSE 0
           postDiv == IF UsesNextOpen THEN 0 ELSE expDiv
           cashPre == cash + preDiv
           divCashPre == divCash + preDiv
           \* Independent raw cash & cash-clamp shortfall
           rawCashAfterExec ==
               cashPre + expSell - expBuy - r.impact_cost - r.fees - r.spread_cost
           expShortfall == IF rawCashAfterExec < 0 THEN -rawCashAfterExec ELSE 0
           clampedCash == IF rawCashAfterExec < 0 THEN 0 ELSE rawCashAfterExec
           expCashFinal == clampedCash + postDiv
           \* Independent settlement queue transition using expected_sell_side_costs
           mat == IF HasSettlement
                  THEN AllDueMature(pending, r.exec_day)
                  ELSE [rem |-> <<>>, matured |-> 0]
           expSettledPre == cashPre - InTransit(mat.rem)
           netSell == Max0(expSell - r.expected_sell_side_costs)
           expNewSettleDay == r.exec_day + CycleFor(r.exec_day)
           expPendingPost ==
               IF ~HasSettlement THEN <<>>
               ELSE IF netSell > 0
                    THEN Append(mat.rem, [settle_day |-> expNewSettleDay, amount |-> netSell])
                    ELSE mat.rem
           \* Independent tagged dividend reinvestment accounting (v0.2.0: capped by settled cash)
           settledAfterExec == Max0(clampedCash - InTransit(expPendingPost))
           expReinvestBudget == Min2(Max0(divCashPre), Max0(cashPre))
           expReinvestSpent == IF r.reinvest_dividends THEN Max0(cashPre - clampedCash) ELSE 0
           expDivCashPost ==
               Min2(
                   settledAfterExec,
                   IF r.reinvest_dividends
                   THEN Max0(divCashPre - expReinvestSpent)
                   ELSE Max0(divCashPre)
               ) + postDiv
           tradeTol == ProdTol(r.signed_delta)
           divTol == ProdTol(divHoldings)
           navTol == ProdTol(r.holdings)
           cashTol == tradeTol + divTol + Tol
       IN
       \* 1. Chronology & mode mutual exclusion
       /\ r.day = expectedValDay
       /\ r.val_day = expectedValDay
       /\ r.exec_day = expectedExecDay
       /\ ~(r.rebalance /\ r.reinvest_dividends)
       \* 2. Exact holdings transition & array lengths
       /\ Len(r.holdings) = NumAssets
       /\ Len(r.signed_delta) = NumAssets
       /\ Len(r.exec_prices) = NumAssets
       /\ Len(r.base_close_prices) = NumAssets
       /\ Len(r.div_rates) = NumAssets
       /\ \A a \in 1..NumAssets: r.holdings[a] = holdings[a] + r.signed_delta[a]
       \* 3. Independent buy/sell notionals & authoritative NAV
       /\ Abs(r.buy_notional - expBuy) <= tradeTol
       /\ Abs(r.sell_notional - expSell) <= tradeTol
       /\ Abs(r.nav - (r.cash + expEquity)) <= navTol
       \* 4. Independent dividend entitlement & non-negative dividend tag
       /\ Abs(r.div_income - expDiv) <= divTol
       /\ r.div_cash >= 0
       /\ Abs(r.div_cash - expDivCashPost) <= cashTol
       \* 5. Independent cash conservation & non-negative clamp shortfall
       /\ r.shortfall >= 0
       /\ Abs(r.shortfall - expShortfall) <= cashTol
       /\ Abs(r.cash - expCashFinal) <= cashTol
       \* 6. Mode rules (hold & dividend reinvestment)
       /\ ((~r.rebalance /\ ~r.reinvest_dividends) =>
             \A a \in 1..NumAssets: r.signed_delta[a] = 0)
       /\ (r.reinvest_dividends =>
             /\ \A a \in 1..NumAssets: r.signed_delta[a] >= 0
             /\ Abs(r.reinvest_budget - expReinvestBudget) <= cashTol
             /\ Abs(r.reinvest_spent - expReinvestSpent) <= cashTol
             /\ r.reinvest_spent <= expReinvestBudget + cashTol)
       \* 7. Independent sell-side costs & settlement queue transition
       /\ Abs(r.sell_side_costs - r.expected_sell_side_costs) <= tradeTol
       /\ (HasSettlement =>
             /\ Abs(r.settled_cash_pre - expSettledPre) <= cashTol
             /\ expBuy <= Max0(expSettledPre) + cashTol
             /\ QueuesMatch(expPendingPost, r.pending_post, tradeTol)
             /\ Abs(r.in_transit_post - InTransit(expPendingPost)) <= tradeTol + Len(expPendingPost) * Tol)
       \* Advance state: after QueuesMatch proves Python's pending_post matches
       \* expPendingPost within step tradeTol, carry r.pending_post forward so
       \* step-k price quantization does not trigger false drift on later buy-only steps.
       /\ idx' = idx + 1
       /\ day' = r.day
       /\ lastExecDay' = r.exec_day
       /\ cash' = r.cash
       /\ holdings' = r.holdings
       /\ pending' = r.pending_post
       /\ divCash' = r.div_cash
       /\ cumQueued' = cumQueued + (IF HasSettlement /\ Len(r.pending_post) > Len(mat.rem)
                                    THEN r.pending_post[Len(r.pending_post)].amount
                                    ELSE 0)
       /\ cumMatured' = cumMatured + mat.matured
       /\ lastShortfall' = r.shortfall

Done ==
    /\ idx = Len(Trace)
    /\ UNCHANGED vars

Next == TraceStep \/ Done
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

\* ── Structural invariants (must hold on all valid v0.1.0 traces) ─────────

NoShorting ==
    \A a \in 1..NumAssets: holdings[a] >= 0

CashNonNegative ==
    cash >= 0

NoStalePending ==
    \A i \in 1..Len(pending): pending[i].settle_day > lastExecDay

PendingConservation ==
    InTransit(pending) = cumQueued - cumMatured

\* ── Normative invariants (catch v0.1.0 defects MF-FV-03 / MF-FV-07) ──────

SettledCashNonNegative ==
    cash >= InTransit(pending) - Tol

DividendTagBoundedBySettledCash ==
    divCash <= (cash - InTransit(pending)) + Tol

DividendTagBoundedByCash ==
    divCash <= cash + Tol

ZeroShortfall ==
    lastShortfall = 0

\* ── Trace completeness (prevents silent early deadlock) ──────────────────

TraceCompleted == <>(idx = Len(Trace))

=============================================================================
