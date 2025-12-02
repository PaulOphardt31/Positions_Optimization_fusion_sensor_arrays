This project entails the code for the optimization of the sensor positions for sensor arrays which consist of strainmeter as well as seismometer.
The goal is to find the lowest Wiener filter residual, targeting the NN signal at the TM.
For the WF, correlations between the sensors, and between the sensors and the target have to be calculated.
These are listes on the core.py file. They can be imported and calculated. Some examples are shown in the script Validation.
core.py also entails the residual function, which calculates the residual for a fusion sensor array from the position of the sensors.
With this function alone, the optimization script DE_CMA.py is setup. It executes a search for the optimal positions using a combination of Differential
Evoltion and Covariant Matrix Adaption. It works by passing the seismic wave variables, the number of trials searched for and the area search in (boundaries
of the solutions). Further, the number of seismometer and strainmeter needs to be specified.
The script can be fine tuned, e.g. by increaseing the DE or CMA population size. This does however, not necessarily improve the algorithm. There is a certain
stochastic in its usage, even finetuned it will not necessarily always find the best minimum! Rather, this depends on the initial corase search of the DE
which can be stuck in a local minima. CMA then find the best minimum in a small region around the DE final result but therefore cannot correct if it is far from
the global minimum. Therefore i let the algorithm run often and for different factors for the area searches, I usually go up to one wavelength in 0.1 steps
and search about 10 times. This can be increased if unsure of the results or for complex optimizations.
