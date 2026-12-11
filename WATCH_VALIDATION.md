# Apple Watch validation - 11 December 2026

These are exploratory trials from one wearer, not a final accuracy benchmark.
The saved dataset experiments remain separate from these watch findings.
Aggregate counts and checks are recorded in
[results/watch_validation_2026-12-11.json](results/watch_validation_2026-12-11.json).
Personal sensor recordings remain outside Git.

## Setup and counted comparisons

Sensor Logger forwarded Apple Watch Wrist Motion through the paired iPhone.
Standardised units were enabled; gesture input was converted to 16 Hz using
`sensor_logger`, source `watch` and axes `x,y,z`.
The wearer reported keeping the same watch orientation/settings between wrists.

For each hand, the wearer confirmed 3 bites, 3 straw sips and 3 cup sips.
Actual timings differed from the schedule. Four models were replayed on the
same saved inputs; the following are predicted counts, not correct-event totals.

- **90 degrees + noise (`fd1_cnn_causal_la1_rot90_noise`):**
  left 2 bite / 1 sip events; right 3 bite / 3 sip events.
- **90 degrees without noise (`fd1_cnn_causal_la1_rot90`):**
  left 2 bite / 0 sip events; right 2 bite / 1 sip events.
- **180 degrees + mild noise (`fd1_cnn_causal_la1_rot180_noise_mild`):**
  left 2 bite / 4 sip events; right 1 bite / 5 sip events.
- **CNN-GRU (`fd1_cnn_gru_cw_none`):**
  no bite or sip events on either counted recording with the original axes.

Streaming and offline event counts agreed for these original-axis comparisons.
Earlier trials included a bite mislabeled as a sip, one continuous sip counted
twice, and successive small bites merged into one event. Counts alone cannot
distinguish correct detections, false positives, duplicates and class errors.
Precise action boundaries and negative-phase timings were not annotated, so
event precision, recall, F1 and false-positive rates are not reported.

The left recording lasted about 112 seconds and the right about 162 seconds,
rather than the planned 230 seconds. The right recording contains an 8.18-second
gap near 85.79-93.97 seconds and three approximately one-second gaps. The current
converter repeats previous values across missing intervals. Those values are
not measured motion and limit interpretation of affected predictions.

## Orientation investigation

Ten recordings were checked with the original axes and exploratory per-hand
rotation candidates: 80 model/mapping combinations. The candidates were selected
from the earlier GRU exploratory recordings before applying them to the later
counted recordings. They are not physically verified watch-to-training mappings.

- GRU detected 7 bite and 8 sip events in a six-minute native KU Leuven excerpt
  containing 10 annotated bites and 8 sips. This confirms the checkpoint responds
  to native dataset features; it is not a new matched-event benchmark.
- With candidate `-y,x,z`, GRU produced 6 bite events for the 3 reported bites
  on the left counted recording.
- With candidate `y,-x,z`, the noise CNN produced 0 bite and 6 sip events
  on the right counted recording.
- Candidate mappings preserve vector magnitudes but change direction channels.
  Their trade-offs establish orientation sensitivity, not a universal correction.
- Four mapped GRU comparisons had different streaming/offline event counts.
  The remaining 76 combinations agreed. The cause was not established; no
  streaming-context or counting-rule fix was applied.

Sensor Logger standardisation aligns platform conventions; it does not establish
the physical alignment with the Shimmer training wristbands. Our checkpoints
were trained with separate raw left/right wrist files. Adding the source paper's
hand-mirroring procedure only at inference would change that training convention.

## Provisional demonstration configuration

Use `fd1_cnn_causal_la1_rot90_noise`, source `watch`, profile `sensor_logger`,
axes `x,y,z`, on the right eating hand with the tested watch mounting.
This is a practical candidate supported by dataset results and preliminary
watch behavior, not a demonstrated winner for every hand or action.
Left-hand sip misses and occasional counting/classification errors remain.
No model weights, normalization statistics, axis defaults or inference rules
were changed for this selection.

All 9 tracked checkpoints passed checksum, strict-loading and finite-output
checks. The 46 Python regression tests passed. Software checks do not measure
recognition accuracy. The hosted API inspected on 11 December still listed
five older gesture models; the newer rotation/noise models require deployment
and an end-to-end hosted check.

## Clemson: separate validation status

The short watch trials used only the gesture model. They do not test the Clemson
eating-episode model. A separate native-feature check used test recording P2016
with three labelled eating intervals. All 302 streaming window scores matched
the equivalent direct model calculations. This is one pipeline check, not a new
full-dataset evaluation or proof of watch-to-Clemson transfer.

The current Clemson model uses 5,400 samples at 15 Hz (six minutes) and a
2,700-sample stride (three minutes). The first estimate is available after
six minutes of recorded history, then every three minutes. A meal itself does
not have to last six minutes; each window can contain both eating and other
activity. Further delay is possible because scores must cross the episode
thresholds. Before the first window, there is no model estimate.

Six minutes is a fixed project baseline supported by earlier Clemson research.
Sharma and Hoover compared window lengths and selected six minutes because
longer windows gave little additional benefit in their experiment. Longer
context captures behavior between bites, with a trade-off for short snacks.
We have not performed our own window-length ablation or reproduced their
architecture, sampling stride and evaluation protocol exactly.

Keep the current checkpoint and six-minute window for the present results.
Changing only the live window length would invalidate that trained/tested
configuration. A shorter-window study would need new training windows, retraining
and validation-based threshold selection before final test evaluation.

## Remaining work

- Annotate actual event intervals and non-eating periods before reporting watch
  precision, recall or false-positive rates. Use fresh data for final evaluation
  after selecting a mapping/model on development data.
- Verify physical sensor alignment and handle/flag timestamp gaps; do not choose
  an axis mapping merely to force predicted counts to match actual totals.
- Validate a complete watch meal separately if live Clemson accuracy is claimed.
  Record normal activity before the meal, the full meal, and six to nine minutes
  afterward, noting actual meal boundaries. A labelled dataset replay can
  demonstrate the software while real-watch validation remains pending.
- Verify the hosted deployment, record a backup demonstration, and update the
  final poster/report with these limitations.

## Sources

- [Sensor Logger coordinate conventions](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/COORDINATES.md).
- [KU Leuven source study, preprocessing](https://arxiv.org/html/2401.05376v2#S3.SS5),
  and the downloaded dataset README (raw left-hand data are not mirrored).
- [Sharma and Hoover, 2022, section 3.1](https://pmc.ncbi.nlm.nih.gov/articles/PMC8869422/):
  Clemson window-length rationale. Its published scores are not our scores.
