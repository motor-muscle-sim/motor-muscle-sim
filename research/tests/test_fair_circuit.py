import numpy as np
from motor_muscle.fair_circuit import simulate

def test_partition_invariance_with_thermal_heterogeneity():
    a=simulate(n=2,seeds=2,duration=.1,scenario='thermal',bias=1)
    b=simulate(n=64,seeds=2,duration=.1,scenario='thermal',bias=1)
    for key in a:
        np.testing.assert_allclose(a[key],b[key],rtol=1e-10,atol=1e-10)

def test_timestep_convergence():
    a=simulate(seeds=2,duration=.1,dt=.001)
    b=simulate(seeds=2,duration=.1,dt=.0005)
    np.testing.assert_allclose(a['final_angle_rad'],b['final_angle_rad'],atol=1e-4)
