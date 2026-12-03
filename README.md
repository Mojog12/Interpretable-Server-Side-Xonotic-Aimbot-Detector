This is a proof-of-concept for a server-side aimbot detection system in Xonotic 0.8.6 InstaGib. The anticheat_tick_log.patch must be applied to anticheat.qc in the Xonotic server code and then recompiled.

aimlog_analyze.py is a command line utility that analyzes the logs produced by the server patch and evaluates it on 6 criteria. It returns a suspicion score from 0-100 based on that criteria. It needs a baseline log of known legitimate play in order to function. One is provided in the Instagib_Anonymized folder.

Designed for InstaGib Deathmatch, has not been tested in other gamemodes.

Logs have been anonymized to hide the original usernames. Uploaded into 2 parts due to file size limits. To properly use run_all.sh to analyze all files at once, unzip both archives into one directory. You may need to modify the file paths for run_all.sh.

Feel free to modify this program, it has many limitations currently.

AI Disclosure: Claude Sonnet 5.5 was used for the scripts.
