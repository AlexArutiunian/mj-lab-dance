import unittest
from types import SimpleNamespace
import numpy as np
from .replay_sorter_ik import solve_arms


class FallbackTests(unittest.TestCase):
    def engine(self,failed):
        engine=SimpleNamespace(init_data=np.zeros(2),smooth_filter=SimpleNamespace(_data_queue=[],_filtered_data=np.zeros(2)),
            reduced_robot=SimpleNamespace(model=SimpleNamespace(lowerPositionLimit=np.full(2,-1.),upperPositionLimit=np.ones(2))),
            _configuration_is_torso_safe=lambda q:True)
        def solve(*args,current_lr_arm_motor_q=None,**kwargs):
            engine.init_data=np.full(2,.9 if failed else .1)
            return (current_lr_arm_motor_q if failed else engine.init_data.copy()),np.zeros(2)
        engine.solve_ik=solve
        return engine

    def test_failed_debug_iterate_does_not_poison_next_command(self):
        engine=self.engine(True);result=solve_arms(engine,None,None,None,None)
        np.testing.assert_array_equal(result,[0,0]);np.testing.assert_array_equal(engine.init_data,[0,0])
        np.testing.assert_array_equal(engine.smooth_filter._data_queue[0],[0,0])
        self.assertEqual(engine.rejected_solves,1)

    def test_successful_command_is_accepted(self):
        engine=self.engine(False);result=solve_arms(engine,None,None,None,None)
        np.testing.assert_array_equal(result,[.1,.1])
        self.assertEqual(getattr(engine,'rejected_solves',0),0)


if __name__=='__main__':unittest.main()
