# Apple Watch findings

## 11 December - counted comparisons

One wearer took 3 bites and 6 sips per hand. These are predicted counts,
not confirmed correct detections:

- **90 degrees + noise:** left 2 bites / 1 sip; right 3 bites / 3 sips.
- **90 degrees without noise:** left 2 bites / 0 sips; right 2 bites / 1 sip.
- **180 degrees + mild noise:** left 2 bites / 4 sips; right 1 bite / 5 sips.
- **CNN-GRU:** no detections on either hand with the original axes.

Results varied by hand and drinking method. We observed missed actions,
wrong labels, double-counted sips and merged bites. Changing the axes made
GRU respond but also overcount, so no reliable orientation fix was found.

**Provisional demo choice:** 90 degrees + noise on the right eating hand.

These small trials do not establish watch accuracy: exact event times were
unavailable, and the right recording had an 8.2-second data gap. Clemson
whole-meal detection was not tested in these trials.

[Detailed results](results/watch_validation_2026-12-11.json)

## 12 December - Clemson watch trial

- Right eating hand; yogurt with a spoon and cup drinking, without a straw.
- Recorded 18:04; reported eating/drinking around 7:00-8:15.
- **Gesture model (`rot90_noise`): 6 bites and 4 sips**, all confirmed correct
  in count and timing by the wearer. No predicted events outside that period.
- **Clemson: no eating episode detected.** Its highest smoothed score was
  0.446, below the 0.45 start threshold, and occurred after eating had stopped.
- One brief, approximately 75-second eating period and wearer confirmation
  do not establish independent event accuracy or longer-meal performance.

[Scores and events](results/watch_trials/2026-12-12-clemson/summary.json)
and [replay recording](results/watch_trials/2026-12-12-clemson/recording.jsonl).
The replay keeps watch vectors and relative times; other sensor data and
identifying message metadata were removed. The original remains local.

```powershell
python scripts/live/run_live.py --gesture-run fd1_cnn_causal_la1_rot90_noise --meal-run clemson_cnn_pw_none --profile sensor_logger --sensor-source watch --replay results/watch_trials/2026-12-12-clemson/recording.jsonl --speed 1 --ui 8050
```
