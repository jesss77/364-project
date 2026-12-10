# Regression checks

From the repository root, install the server dependencies and HTTPX into your
Python environment, then run the tests:

```powershell
python -m pip install -r deploy/server/requirements.txt httpx
python -m unittest discover -s tests -v
```

The suite checks closing a bite/sip at Stop, empty and repeated stops, pending
look-ahead, rejecting replay uploads into used sessions, and finalization across
all available tracked gesture models. API requests run in-process; no cloud account
or real recording is required.

Known-label fixtures establish event boundaries independently of learned model
accuracy. Real-checkpoint checks use generated motion only. These tests do not
establish watch accuracy or real-phone performance. At the end of a recording,
future context is unavailable; final model labels use the model's existing
end-of-recording behavior.


The local dashboard setup checks cover local model discovery, phone/watch
selection, optional meal selection, rejecting changes during an active session,
clean restart after Stop, and the separation of the browser controls from the
sensor push listener. Loopback HTTP checks need local networking enabled.
These checks use generated input and do not measure recognition accuracy.


## Q5 normalization

```powershell
python -m unittest discover -s tests -p test_q5_normalization.py -v
```

The Q5 checks use small in-memory synthetic recordings. They verify that held-out
users do not contribute to the mean/std, overlapping windows do not duplicate
recordings, statistics remain frozen across base training/adaptation/scoring,
and each fold records its own provenance. Invalid statistics and attempts to
overwrite an existing result folder are rejected. A tiny CPU run exercises the
actual training, adaptation and scoring functions; no full dataset experiment
or GPU job is started.
