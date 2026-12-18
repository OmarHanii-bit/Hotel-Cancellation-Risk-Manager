# Live Pilot Protocol - Model-Ranked Outreach

**Status:** protocol ready; not executed. A live guest-traffic experiment
requires a hotel partner, reservation-system integration, and contact-centre
capacity. The historical Hotel Booking Demand dataset contains no intervention
or contact-cost data, so the offline randomized replay in
`reports/experiment_report.json` measures targeting efficiency only, not causal
retention uplift.

- Related dashboard page: **Production**
- Related evidence: `reports/experiment_report.json`
- Monitoring guide: [`PRODUCTION_MONITORING.md`](PRODUCTION_MONITORING.md)

---

## 1. Question

Among newly created reservations, does using the saved cancellation-risk model
to prioritise a limited human outreach capacity prevent more cancellations than
allocating the same capacity at random, without harming guests?

The offline replay shows the model-ranked policy captures `51.1%` of test-set
cancellations when contacting the top `20%` of bookings, versus `20.0%` for
random contact of the same size (absolute lift `+31.1 pp`, bootstrap 95% CI
`50.3%-51.8%` for the model capture rate; random replay p-value `0.0002` from
5,000 random allocations). That is a prioritisation result. Whether outreach
actually changes guest behaviour must be measured in a live randomized trial.

---

## 2. Design summary

| Item | Proposal |
|---|---|
| Unit of randomisation | Individual reservation at booking creation |
| Allocation ratio | 1:1 |
| Arm A: model-prioritised | Contact team uses the model score to prioritise and contact the highest-risk share of bookings assigned to the contact budget (planned `20%` of the arm) through a standard human confirmation call/email |
| Arm B: random-budget control | Same contact volume (`20%` of the arm) selected uniformly at random for the same confirmation touchpoint |
| Standard flow | Both arms keep the hotel's existing confirmation and cancellation policy |
| Primary endpoint | Cancellation rate among all eligible bookings in the arm at arrival + 7 days (intention-to-treat) |
| Design test | Two-sided two-proportion z-test, alpha `0.05` |
| Secondary analysis | Pre-specified logistic regression adjusting for hotel, arrival month, market segment, and baseline risk decile |
| Randomisation hygiene | Central seeded allocation performed before any outreach; assignment logged; no reassignment after outcome observation |

Randomisation is stratified by hotel, arrival month, market segment, and
baseline risk band to protect balance. Contacted bookings in both arms receive
the same approved script, channel, and timing; only the selection rule differs.

**Why this isolates targeting:** both arms receive the same number of
touchpoints. Any difference in cancellation rate or capture is attributable to
which bookings the model selected, not to the mere existence of an outreach
programme.

---

## 3. Power analysis (real data)

Baseline cancellation rate from the test set: **37.26%** (8,836 cancellations
out of 23,715 bookings). Minimum per-arm sample size for a 1:1 live pilot at
power 0.80, alpha 0.05 (two-sided two-proportion test):

| Absolute reduction in cancellation rate | Relative reduction | Bookings per arm | Total bookings |
|---:|---:|---:|---:|
| 1.0 pp | 2.7% | 36,634 | 73,268 |
| 2.0 pp | 5.4% | 9,142 | 18,284 |
| 3.0 pp | 8.1% | 4,055 | 8,110 |
| 5.0 pp | 13.4% | 1,454 | 2,908 |

These sizes are conservative for an overall intention-to-treat cancellation
endpoint; a per-contact effect would have a different power calculation and
should be pre-registered if used as primary.

If the pilot used the same per-arm size as the 20%-budget test contact count
(4,743 bookings per arm), achieved power would be:

| Absolute reduction | Achieved power |
|---:|---:|
| 1.0 pp | 17.0% |
| 2.0 pp | 52.2% |
| 3.0 pp | 85.8% |
| 5.0 pp | 99.9% |

Before launch, recompute the baseline cancellation rate and contact-cost
assumptions from the partner hotel's most recent resolved 8-12 weeks, then pick
the target detectable effect accordingly. A pilot sized for 1 pp requires a long
window; a pilot sized for 3-5 pp is faster but cannot rule out smaller effects.

---

## 4. Endpoints and analysis

**Primary endpoint**

- Intention-to-treat cancellation rate at arrival + 7 days, compared between
  arms using a two-sided two-proportion z-test at alpha `0.05`, reported with a
  95% confidence interval and risk difference in percentage points.

**Secondary endpoints**

- Cancellations captured per 100 outreach contacts.
- Completed stays / retention conversion after contact.
- Contact cost per retained booking and cost per cancellation prevented.
- Contact attempts, reach rate, and guest opt-out/complaint rate.
- Calibration and drift: Brier score, ECE, score PSI, and alert share by week.

**Pre-specified analyses**

- Intention-to-treat as primary; per-protocol as secondary, clearly labelled.
- Adjusted logistic regression with arm plus pre-specified covariates.
- Subgroup summaries by market segment and lead-time band are exploratory unless
  powered; report counts and avoid overclaiming small cells (mirror the notebook
  masking discipline: segments with fewer than 50 bookings and cells with fewer
  than 10 are not presented as stable rates).
- No repeated unplanned significance tests; if interim looks are required, use a
  pre-registered alpha-spending rule.
- Report all randomized bookings and any exclusions; do not drop difficult
  cases from the primary analysis.

---

## 5. Guardrails and responsible use

1. **No denial of service, punitive pricing, or automated cancellation.** The
   score prioritises a human conversation; it never rejects a guest or changes
   terms punitively.
2. **Human agents** place every contact using an approved script and the
   hotel's fair-treatment policy.
3. **Transparency and privacy:** disclose the outreach purpose, follow
   applicable data-protection rules, minimise stored personal data, and keep an
   auditable log of score, assignment, contact attempt, outcome, and timestamp.
4. **Fairness monitoring:** the model uses booking attributes, not protected
   personal characteristics; still monitor contact and outcome disparities by
   available segment proxies and investigate unexpected gaps.
5. **Stopping rules:** pause the pilot if guest complaints, opt-outs, or adverse
   guest outcomes exceed the partner's agreed threshold; roll back to standard
   flow if drift triggers the production monitoring alert rules.
6. **No causal-vs-ranking confusion:** the offline replay already estimates
   targeting lift; the live pilot is what estimates retention uplift.
7. **Data sharing:** only aggregated, de-identified summary outputs are
   committed to the repository; no raw pilot guest data is added to Git.

---

## 6. Execution checklist

- [ ] Hotel partner and compliance approval obtained.
- [ ] PMS/reservation feed provides the required booking-time fields and a
      stable outcome status at arrival + 7 days.
- [ ] Sample-size target chosen from the partner's recent baseline rate.
- [ ] Allocation service implemented with seed, stratification, and audit log.
- [ ] Contact script, channel, timing, and capacity agreed.
- [ ] Dashboards/alerts for weekly score PSI, calibration ECE, and alert share.
- [ ] Pre-registration of primary endpoint, exclusions, analysis plan, and
      stopping rules filed before launch.
- [ ] Analysis of the primary endpoint and full disclosure of limitations.

Without these steps, the honest status is: **offline replay and monitoring
complete; live experimental validation pending a hotel partner.**
