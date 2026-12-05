"""Regression checks for sharing the training DR recipe with stratification."""

import unittest

from partymimic.dr import DomainRandCfg, action_lag, apply_training_dr
from partymimic.robot import get_robot


class TrainingDRTest(unittest.TestCase):
    def test_checkpoint_recipe(self):
        cfg = dict(wrist_payload=2, payload_p0=.25, dr_solref="0.01,0.03", dr_dampratio="1,1",
                   dr_armature="0.8,1.2", dr_damping="0.8,1.2", dr_torsion="", dr_kp="", act_lag="1,4")
        robot = get_robot("g1mj")
        self.assertEqual(apply_training_dr(robot, cfg).dr,
                         DomainRandCfg(wrist_payload=2, payload_p0=.25, static=True, solref_geoms=".*_collision",
                                       solref_timeconst=(.01, .03), solref_dampratio=(1, 1),
                                       damping_range=(.8, 1.2), armature_range=(.8, 1.2)))
        self.assertEqual(robot.dr, DomainRandCfg())
        self.assertEqual(action_lag(cfg), (1, 4))

    def test_disabled_recipe_leaves_robot_defaults(self):
        cfg = dict(wrist_payload=0, dr_solref="", dr_armature="", dr_damping="", dr_torsion="", dr_kp="")
        robot = get_robot("g1mj")
        self.assertEqual(apply_training_dr(robot, cfg), robot)
