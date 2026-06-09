
# Advisor Notes

## Current Status
- Waiting to receive PPG datasets from Fatemeh and Arfina.
- Planning to review Arfina’s current pipeline before adapting the prototype to real PPG data.

## Banavar's Response

Below are my questions and Dr. Banavar’s responses.

Do we have a PPG dataset?
We have a few. Please get them from Fatemeh and Arfina. 

Is file format csv?
Each one is different. One of the things your agent will have to do is reconcile different file formats so you don't have to. 

Are we doing identification, verification, or both?
We can do anything. We are defining the problem. 

I know how to do feature extraction for now, i am not sure about preprocessing part, but we can work on it if you want.
See the pipeline Arfina is using. You can replicate that for now. 

Should the agent mainly choose tools and generate reports, or should it also make model decisions?
It should make model decisions. See my note below about next steps. 

Next steps: 
- Have the agent run multiple models and compare the results. The agent should then pick the best model for further execution. 
- Load multiple datasets with the same columns, but different data points. Each can be in a different format (csv, xls, etc), and have the agent combine them into a single dataset.
- Load multiple datasets where the rows belong to the same data points, but the features are split between the different files. There will be one index column in each file that will allow the agent to link the different data points. In the use case above, you are just adding rows. In this use case, you are not adding rows, but stacking columns. 