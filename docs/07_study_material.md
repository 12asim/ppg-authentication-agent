What is PPG? 
 - PPG is a light-based signal that tracks blood-volume changes in your tissue, usually from a finger, wrist, or sensor.

What does the raw data file look like?
 - Usually it’s just numbers over time, like timestamp + PPG value. Basically a signal table.

How do you plot the signal? 
 - Put time on the x-axis and PPG value on the y-axis. Then you can see the heartbeat-like waves.

How do you clean/filter the signal? 
 - Raw PPG is noisy, so we remove junk like motion noise, drifting, and weird bad sections before using it.

How do you detect heartbeats/peaks? 
 - We find the repeated peaks in the wave. Those peaks usually line up with heartbeats.

How do you extract features? 
 - We pull useful patterns from the signal, like peak height, time between beats, waveform shape, and frequency info.

How does authentication work?
 - We test whether someone’s PPG pattern is unique enough to verify who they are.

How do you compare models?
 - We run different algorithms on the same data and compare which one performs best using metrics like accuracy or error rate.

How do you make the agent automate the pipeline? 
 - The agent runs the whole process: load data, clean it, extract features, test algorithms, compare results, and make a report.

How do you explain the results in a report? 
 - You explain what data you used, what steps you ran, which model worked best, and what the results mean.
 

Explanation of the project:

    My project is about building an AI-assisted pipeline for PPG data. PPG is a light-based signal that measures blood-volume changes over time. The pipeline cleans the signal, extracts useful patterns and vital signs, tests different authentication algorithms, and then generates a report explaining the results.