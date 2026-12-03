This is a proof-of-concept for a server-side aimbot detection system in Xonotic 0.8.6. The anticheat_tick_log.patch must be applied to anticheat.qc in the Xonotic server code and then recompiled.

aimlog_analyze.py is a command line utility that analyzes the logs produced by the server patch and evaluates it on 6 criteria. It returns a suspicion score from 0-100 based on that criteria.

AI Disclosure: Claude Sonnet 5.5 was used for the scripts.
