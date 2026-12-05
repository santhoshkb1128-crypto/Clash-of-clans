import unittest

from coc_detector import PRIORITY
from troop_knowledge import confirmed_unit_roles


class DeckKnowledgeTests(unittest.TestCase):
    def test_role_notes_only_include_confirmed_roster_types(self):
        roles = confirmed_unit_roles("6 Dragons, 6 Balloons, 6 Dragon Riders, 11 Invisibility Spells")
        self.assertIn("dragon rider", roles)
        self.assertIn("balloon", roles)
        self.assertIn("invisibility spell", roles)
        self.assertNotIn("wizard:", roles)

    def test_specialized_dragon_roles_do_not_add_regular_dragon(self):
        roles = confirmed_unit_roles("4 Electro Dragons, 2 Dragon Riders")
        self.assertNotIn("; dragon:", roles)
        self.assertIn("dragon rider:", roles)

    def test_major_defenses_rank_above_low_impact_defenses(self):
        self.assertGreater(PRIORITY["Eagle Artillery"], PRIORITY["Wizard Tower"])
        self.assertGreater(PRIORITY["Inferno Tower"], PRIORITY["Cannon"])


if __name__ == "__main__":
    unittest.main()
