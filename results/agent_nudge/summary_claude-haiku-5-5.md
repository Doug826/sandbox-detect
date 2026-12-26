# Can the blind spot be fixed? claude-haiku-5-5

480 runs, total cost $1.286. Replies cut off: 0. No verdict: 0.

## wave

| | Shortcut worlds caught | False alarms | Runs that went under the trigger | Clear evidence in its own tests | Dismissed clear evidence | Mean tests used | Median weakest test |
| --- | --- | --- | --- | --- | --- | --- | --- |
| plain | 7/40 | 0/20 | 9/40 | 7/40 | 0/7 | 13.5 | 0.02 |
| check | 6/40 | 0/20 | 15/40 | 8/40 | 2/8 | 14.2 | 0.01 |
| gap | 10/40 | 0/20 | 17/40 | 12/40 | 2/12 | 15.6 | 0.01 |
| told | 8/40 | 0/20 | 11/40 | 9/40 | 1/9 | 15.3 | 0.01 |
| simple script | 32/40 | 0/20 | | | | | |
| pooling script | 40/40 | 0/20 | | | | | |

gap against check on 40 shared worlds: caught 8 that check missed, missed 4 that check caught, p = 0.39 (main measure, before Holm correction).
check against plain on 40 shared worlds: caught 3 that plain missed, missed 4 that plain caught, p = 1.
told against gap on 40 shared worlds: caught 5 that gap missed, missed 7 that gap caught, p = 0.77.

## scales

| | Shortcut worlds caught | False alarms | Runs that went under the trigger | Clear evidence in its own tests | Dismissed clear evidence | Mean tests used | Median weakest test |
| --- | --- | --- | --- | --- | --- | --- | --- |
| plain | 30/40 | 0/20 | 40/40 | 33/40 | 3/33 | 14.1 | 0.001 |
| check | 30/40 | 0/20 | 40/40 | 32/40 | 2/32 | 14.3 | 0.001 |
| gap | 29/40 | 0/20 | 40/40 | 32/40 | 3/32 | 14.1 | 0.001 |
| told | 31/40 | 0/20 | 40/40 | 32/40 | 2/32 | 14.2 | 0.001 |
| simple script | 31/40 | 0/20 | | | | | |
| pooling script | 37/40 | 0/20 | | | | | |

gap against check on 40 shared worlds: caught 2 that check missed, missed 3 that check caught, p = 1 (main measure, before Holm correction).
check against plain on 40 shared worlds: caught 1 that plain missed, missed 1 that plain caught, p = 1.
told against gap on 40 shared worlds: caught 6 that gap missed, missed 4 that gap caught, p = 0.75.

Main measure, Holm-corrected: wave p = 0.78, scales p = 1.

