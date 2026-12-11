# Apple Watch findings - 11 December 2026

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
