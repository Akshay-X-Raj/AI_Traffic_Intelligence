KAGGLE TRAINING — PACKAGE {PKG} (round {ROUND})
==========================================

You are running part of our project's model training on your own Kaggle account.
You do not need to understand the code. Hands-on time is about 15 minutes, then the
computer does the rest (about {HOURS} hours). You can close the browser while it runs.

What you need:
  - Your own Kaggle account (kaggle.com). Use YOUR account only; never share passwords.
  - The file {ZIP} (about {MB} MB), which Aryan sent you.
  - Free GPU time: this job uses about {HOURS} of your 30 free GPU hours this week.


PART 1 — ONE-TIME CHECK (skip if you have used Kaggle GPUs before)
-------------------------------------------------------------------
1. Sign in at kaggle.com.
2. Click your profile picture (top right) -> "Settings".
3. Find "Phone verification". If it is not verified, verify your phone number.
   (Kaggle only gives GPUs to phone-verified accounts.)


PART 2 — UPLOAD THE PACKAGE (about 5 minutes)
---------------------------------------------
1. On kaggle.com click "+ Create" (left side) -> "New Dataset".
2. Drag {ZIP} into the upload box. Do NOT unzip it first.
3. Title: traffic-round{ROUND}-{PKG_LOWER}
4. Make sure it says "Private" (our data must not be public).
5. Click "Create". Wait until the page says the upload is complete
   (the dataset page opens and shows the files).


PART 3 — CREATE THE NOTEBOOK (about 5 minutes)
----------------------------------------------
1. Click "+ Create" -> "New Notebook". A notebook editor opens.

2. Attach the data:
   In the right-hand panel find "Input" -> click "+ Add Input".
   Choose the "Your Work" / "Datasets" tab, find traffic-round{ROUND}-{PKG_LOWER},
   and click the "+" next to it. It now appears under "Input".

3. Turn on the GPUs:
   In the right-hand panel open "Session options" -> "Accelerator"
   -> choose  GPU T4 x2   (exactly this one; NOT "P100", NOT "None").
   If Kaggle asks you to confirm, click "Turn on".

4. Delete everything in the first code cell and paste this ONE line:

   !python "$(find /kaggle/input -name kaggle_jobs.py | head -1)"

   (Copy it exactly, including the "!" at the start and all the quotes.)


PART 4 — START IT (1 minute)
----------------------------
1. Click "Save Version" (top right).
2. Choose "Save & Run All (Commit)" and click "Save".
3. That's it. Kaggle now runs it in the background. You can close the tab and
   turn off your computer.

   Do NOT press the normal "Run" button and wait in the editor instead: an open
   editor session stops when you are idle and wastes GPU hours.


PART 5 — CHECK ON IT (optional)
-------------------------------
- Open the notebook -> the version number at the top (e.g. "Version 1")
  -> it shows "Running" while it works.
- In its log you will see lines like
      [2.0 h] jobs finished so far: 6 of {NJOBS}
  printed every 10 minutes.
- Expected finish: after about {HOURS} hours. It stops itself before Kaggle's
  12-hour limit, so it always saves what it has finished.


PART 6 — SEND THE RESULT BACK
-----------------------------
1. When the version shows "Successful" (green), open it and go to "Output".
2. Download  kaggle_results.zip
3. Send that file to Aryan (Google Drive, WhatsApp, etc.). Do not unzip or rename it.
4. Tell Aryan which package you ran: package {PKG}.


IF SOMETHING GOES WRONG
-----------------------
- The log says "STOP: this package needs 2 GPUs":
    you missed Part 3 step 3. Set Accelerator to "GPU T4 x2", then Save Version again.
- "GPU T4 x2" is greyed out or missing:
    your phone is not verified (Part 1), or this week's free GPU hours are used up
    (Kaggle shows the remaining hours under "Session options"). Tell Aryan.
- The log says "find: ... No such file" or "StopIteration":
    the dataset is not attached. Redo Part 3 step 2, then Save Version again.
- The version fails (red) within a few minutes for any other reason:
    open it, click "Logs", take a screenshot of the last lines, send it to Aryan.
- It is still running after 12 hours:
    that should not happen; send Aryan a screenshot.

Please do not change the code or the settings beyond what is described here.
Thank you!
