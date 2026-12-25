--------------------------- MODULE MarketFrictions ---------------------------
(***************************************************************************)
(* Formal state-machine specification of the market-frictions execution    *)
(* engine: cash/holdings conservation, F0 vs F1-F3 dividend chronology,    *)
(* settlement-queue maturity across cycle compression, buy-side cost       *)
(* affordability against settled cash, and tagged dividend reinvestment.   *)
(*                                                                         *)
(* Three boolean flags toggle between the normative v0.2.0 specification   *)
(* and exact v0.1.0 behaviors found in Pilot A:                            *)
(*   - FifoMatureOnly        = TRUE  models MF-FV-02 (head-only maturity)  *)
(*   - StrictSettlementGuard = FALSE models MF-FV-03 (buy costs ignore     *)
(*                                   in-transit cash floor)                *)
(*   - DebitDivOnRebalance   = FALSE models MF-FV-07 (ordinary rebalances  *)
(*                                   do not debit tagged dividend cash)    *)
(***************************************************************************)
EXTENDS Integers, Sequences, FiniteSets

CONSTANTS
    MaxTradeDay,            \* Last decision day where non-hold actions may fire
    MaxDay,                 \* Terminal day (>= MaxTradeDay + InitCycle for liveness)
    InitialCash,            \* Starting cash (integer units)
    Price,                  \* Per-share price (integer units)
    BuyCost,                \* Explicit buy-side cost when buying > 0 shares
    SellCost,               \* Explicit sell-side cost when selling > 0 shares
    HasSettlement,          \* TRUE when cash-account settlement is enabled
    InitCycle,              \* Initial settlement cycle (e.g., 2 or 3)
    T1Day,                  \* First execution day using T+1 (> MaxDay disables)
    UsesNextOpen,           \* TRUE for F1-F3 (exec at day+1), FALSE for F0 (day)
    DivPayDay,              \* Valuation day when shares pay DivPerShare
    DivPerShare,            \* Cash dividend paid per share on DivPayDay
    FifoMatureOnly,         \* FALSE = mature all due; TRUE = v0.1.0 head-only
    StrictSettlementGuard,  \* TRUE = reserve in-transit; FALSE = v0.1.0 guard
    DebitDivOnRebalance     \* TRUE = cap divCash by settled cash; FALSE = v0.1.0

ASSUME MaxTradeDay \in Nat /\ MaxDay \in Nat /\ MaxTradeDay <= MaxDay
ASSUME InitialCash \in Nat /\ Price \in Nat /\ Price > 0
ASSUME BuyCost \in Nat /\ SellCost \in Nat
ASSUME HasSettlement \in BOOLEAN /\ UsesNextOpen \in BOOLEAN
ASSUME InitCycle \in Nat /\ InitCycle >= 1 /\ T1Day \in Nat
ASSUME DivPayDay \in Nat /\ DivPerShare \in Nat

Assets == {1, 2}
TradeDelta == -2..2

VARIABLES
    day,            \* Current bar index (0..MaxDay)
    lastExecDay,    \* Execution day of the most recent step (-1 initially)
    cash,           \* Total cash balance (settled + in-transit)
    holdings,       \* [Assets -> Nat] integer share counts
    pending,        \* Seq([settle_day: Int, amount: Nat])
    divCash,        \* Tagged dividend-reinvestment cash
    cumQueued,      \* Ghost: cumulative net sell proceeds queued
    cumMatured,     \* Ghost: cumulative sell proceeds matured
    cumDividends,   \* Ghost: cumulative cash dividends credited
    cumCosts,       \* Ghost: cumulative fees/spread/impact deducted
    shortfall       \* Ghost: cumulative cash-clamp shortfall

vars == <<day, lastExecDay, cash, holdings, pending, divCash,
          cumQueued, cumMatured, cumDividends, cumCosts, shortfall>>

\* ── Sequence & settlement helpers ────────────────────────────────────────

RECURSIVE SumAmounts(_)
SumAmounts(s) ==
    IF Len(s) = 0 THEN 0
    ELSE Head(s).amount + SumAmounts(Tail(s))

InTransit(q) == SumAmounts(q)

CycleFor(d) == IF d >= T1Day THEN 1 ELSE InitCycle
ExecDay(d) == IF UsesNextOpen THEN d + 1 ELSE d

\* v0.1.0 head-only FIFO maturity (settlement.py:75-79)
RECURSIVE FifoMature(_, _)
FifoMature(q, today) ==
    IF Len(q) = 0 \/ Head(q).settle_day > today
    THEN [rem |-> q, matured |-> 0]
    ELSE LET rest == FifoMature(Tail(q), today)
         IN [rem |-> rest.rem, matured |-> Head(q).amount + rest.matured]

\* Normative maturity: release every entry with settle_day <= today
RECURSIVE AllDueMature(_, _)
AllDueMature(q, today) ==
    IF Len(q) = 0 THEN [rem |-> <<>>, matured |-> 0]
    ELSE LET h == Head(q)
             rest == AllDueMature(Tail(q), today)
         IN IF h.settle_day <= today
            THEN [rem |-> rest.rem, matured |-> h.amount + rest.matured]
            ELSE [rem |-> <<h>> \o rest.rem, matured |-> rest.matured]

MatureQueue(q, today) ==
    IF ~HasSettlement THEN [rem |-> <<>>, matured |-> 0]
    ELSE IF FifoMatureOnly THEN FifoMature(q, today)
    ELSE AllDueMature(q, today)

Max0(x) == IF x > 0 THEN x ELSE 0
Min2(x, y) == IF x <= y THEN x ELSE y

\* ── Initial state ────────────────────────────────────────────────────────

Init ==
    /\ day = 0
    /\ lastExecDay = -1
    /\ cash = InitialCash
    /\ holdings = [a \in Assets |-> 0]
    /\ pending = <<>>
    /\ divCash = 0
    /\ cumQueued = 0
    /\ cumMatured = 0
    /\ cumDividends = 0
    /\ cumCosts = 0
    /\ shortfall = 0

\* ── Shared post-trade accounting transition ──────────────────────────────

ApplyStep(d1, d2, isReinvest) ==
    LET valDay == day + 1
        execDay == ExecDay(day)
        mat == MatureQueue(pending, execDay)
        remQueue == mat.rem
        remInTransit == InTransit(remQueue)
        divBefore == (execDay = valDay)
        preDiv == IF divBefore /\ valDay = DivPayDay
                  THEN (holdings[1] + holdings[2]) * DivPerShare
                  ELSE 0
        cashPre == cash + preDiv
        divCashPre == divCash + preDiv
        settled == cashPre - remInTransit
        buyShares == Max0(d1) + Max0(d2)
        sellShares == Max0(-d1) + Max0(-d2)
        buyNotional == buyShares * Price
        sellNotional == sellShares * Price
        buyCosts == IF buyShares > 0 THEN BuyCost ELSE 0
        sellCosts == IF sellShares > 0 THEN SellCost ELSE 0
        totalCosts == buyCosts + sellCosts
        netSell == IF HasSettlement THEN Max0(sellNotional - sellCosts) ELSE 0
        newPending ==
            IF HasSettlement /\ netSell > 0
            THEN Append(remQueue, [settle_day |-> execDay + CycleFor(execDay), amount |-> netSell])
            ELSE remQueue
        newInTransit == InTransit(newPending)
        rawCashAfter == cashPre + sellNotional - buyNotional - totalCosts
        stepShortfall == IF rawCashAfter < 0 THEN -rawCashAfter ELSE 0
        clampedCash == IF rawCashAfter < 0 THEN 0 ELSE rawCashAfter
        settledAfterExec == Max0(clampedCash - newInTransit)
        newH1 == holdings[1] + d1
        newH2 == holdings[2] + d2
        postDiv == IF (~divBefore) /\ valDay = DivPayDay
                   THEN (newH1 + newH2) * DivPerShare
                   ELSE 0
        spentForReinvest == Max0(cashPre - clampedCash)
        divAfterSpend ==
            IF isReinvest THEN Max0(divCashPre - spentForReinvest)
            ELSE IF DebitDivOnRebalance THEN Min2(divCashPre, settledAfterExec)
            ELSE divCashPre
        reinvestBudget == Min2(divCashPre, cashPre)
    IN
    /\ newH1 >= 0 /\ newH2 >= 0
    /\ IF isReinvest
       THEN /\ d1 >= 0 /\ d2 >= 0 /\ buyShares > 0
            \* Matches Python held-value pro-rata allocation: only buy already-held assets
            /\ (d1 > 0 => holdings[1] > 0)
            /\ (d2 > 0 => holdings[2] > 0)
            /\ divCashPre > 0
            /\ buyNotional + buyCosts <= reinvestBudget
            /\ IF ~HasSettlement THEN rawCashAfter >= 0
               ELSE IF StrictSettlementGuard
                    THEN buyNotional + buyCosts <= settled /\ rawCashAfter >= newInTransit
                    ELSE buyNotional <= settled /\ rawCashAfter >= 0
       ELSE IF ~HasSettlement
            THEN (buyShares = 0 \/ rawCashAfter >= 0)
            ELSE IF StrictSettlementGuard
                 THEN /\ (buyShares = 0 \/ buyNotional + buyCosts <= settled)
                      /\ rawCashAfter >= newInTransit
                 ELSE /\ (buyShares = 0 \/ buyNotional <= settled)
                      /\ (buyShares = 0 \/ rawCashAfter >= 0)
    /\ day' = valDay
    /\ lastExecDay' = execDay
    /\ cash' = clampedCash + postDiv
    /\ holdings' = [a \in Assets |-> IF a = 1 THEN newH1 ELSE newH2]
    /\ pending' = newPending
    /\ divCash' = divAfterSpend + postDiv
    /\ cumQueued' = cumQueued + netSell
    /\ cumMatured' = cumMatured + mat.matured
    /\ cumDividends' = cumDividends + preDiv + postDiv
    /\ cumCosts' = cumCosts + totalCosts
    /\ shortfall' = shortfall + stepShortfall

\* ── Actions ──────────────────────────────────────────────────────────────

StepRebalance ==
    /\ day < MaxTradeDay
    /\ \E d1 \in TradeDelta, d2 \in TradeDelta:
         ApplyStep(d1, d2, FALSE)

StepHold ==
    /\ day < MaxDay
    /\ ApplyStep(0, 0, FALSE)

StepReinvestDividends ==
    /\ day < MaxTradeDay
    /\ \E d1 \in 0..2, d2 \in 0..2:
         ApplyStep(d1, d2, TRUE)

Done ==
    /\ day = MaxDay
    /\ UNCHANGED vars

Next ==
    \/ StepRebalance
    \/ StepHold
    \/ StepReinvestDividends
    \/ Done

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

\* ── Safety Invariants ────────────────────────────────────────────────────

TypeOK ==
    /\ day \in 0..MaxDay
    /\ cash \in Int
    /\ \A a \in Assets: holdings[a] \in Nat
    /\ \A i \in 1..Len(pending):
         /\ pending[i].settle_day \in Int
         /\ pending[i].amount \in Nat
         /\ pending[i].amount > 0
    /\ divCash \in Nat
    /\ cumQueued \in Nat /\ cumMatured \in Nat
    /\ cumDividends \in Nat /\ cumCosts \in Nat /\ shortfall \in Nat

NoShorting ==
    \A a \in Assets: holdings[a] >= 0

CashNonNegative ==
    cash >= 0

\* MF-FV-03 invariant: total cash is always at least unsettled in-transit proceeds
SettledCashNonNegative ==
    cash >= InTransit(pending)

\* MF-FV-02 invariant: no pending entry with settle_day <= lastExecDay stays trapped
NoStalePending ==
    \A i \in 1..Len(pending): pending[i].settle_day > lastExecDay

\* Exact queue-ledger conservation
PendingConservation ==
    InTransit(pending) = cumQueued - cumMatured

\* Exact wealth conservation (at constant Price, cash + equity = initial + div - costs + shortfall)
WealthConservation ==
    cash + (holdings[1] + holdings[2]) * Price =
        InitialCash + cumDividends - cumCosts + shortfall

\* MF-FV-07 + H4 invariant: tagged dividend cash never exceeds settled cash
DividendTagBoundedBySettledCash ==
    divCash <= cash - InTransit(pending)

DividendTagBoundedByCash ==
    divCash <= cash

ZeroShortfall ==
    shortfall = 0

\* ── Action-Level Transition Obligations (checked as temporal PROPERTIES) ─

\* Independently checks dividend chronology on every step:
\*   UsesNextOpen=TRUE  -> paid on pre-trade holdings at day' = DivPayDay
\*   UsesNextOpen=FALSE -> paid on post-trade holdings at day' = DivPayDay
DividendChronologyObligation ==
    [][(day' = day + 1) =>
        LET expDiv ==
            IF day' = DivPayDay
            THEN (IF UsesNextOpen
                  THEN holdings[1] + holdings[2]
                  ELSE holdings'[1] + holdings'[2]) * DivPerShare
            ELSE 0
        IN (cumDividends' - cumDividends) = expDiv]_vars

\* Independently checks settlement queue creation & non-premature maturity on every step
SettlementTimingObligation ==
    [][(day' = day + 1) =>
        LET execD == ExecDay(day)
            sellShares == Max0(holdings[1] - holdings'[1]) + Max0(holdings[2] - holdings'[2])
            expNetSell == IF HasSettlement /\ sellShares > 0
                          THEN Max0(sellShares * Price - SellCost)
                          ELSE 0
            expMat == AllDueMature(pending, execD)
            expPending ==
                IF ~HasSettlement THEN <<>>
                ELSE IF expNetSell > 0
                     THEN Append(expMat.rem, [settle_day |-> execD + CycleFor(execD), amount |-> expNetSell])
                     ELSE expMat.rem
        IN /\ pending' = expPending
           /\ (cumQueued' - cumQueued) = expNetSell
           /\ (cumMatured' - cumMatured) = expMat.matured]_vars

\* ── Liveness Property ────────────────────────────────────────────────────

AllPendingEventuallyMatures ==
    <>(day = MaxDay /\ InTransit(pending) = 0)

=============================================================================
