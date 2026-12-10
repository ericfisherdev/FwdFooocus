"""Tests for the UI scheduler -> (sigma schedule, model-sampling patch) resolver (FWDF-214)."""
import unittest

from modules.scheduler_resolution import (
    AUTOMATIC_SCHEDULER,
    ModelSamplingPatch,
    ResolvedScheduler,
    resolve_scheduler,
)


class TestExplicitSchedulers(unittest.TestCase):
    def test_plain_scheduler_passes_through_without_patch(self):
        for scheduler in ('normal', 'karras', 'exponential', 'sgm_uniform', 'simple',
                          'ddim_uniform', 'turbo', 'align_your_steps'):
            with self.subTest(scheduler=scheduler):
                self.assertEqual(resolve_scheduler('euler', scheduler), ResolvedScheduler(scheduler))

    def test_lcm_scheduler_keeps_sgm_uniform_pairing(self):
        self.assertEqual(resolve_scheduler('lcm', 'lcm'),
                         ResolvedScheduler('sgm_uniform', ModelSamplingPatch.LCM))

    def test_tcd_scheduler_keeps_sgm_uniform_pairing(self):
        self.assertEqual(resolve_scheduler('tcd', 'tcd'),
                         ResolvedScheduler('sgm_uniform', ModelSamplingPatch.TCD))

    def test_edm_scheduler_keeps_karras_pairing(self):
        self.assertEqual(resolve_scheduler('dpmpp_2m_sde_gpu', 'edm_playground_v2.5'),
                         ResolvedScheduler('karras', ModelSamplingPatch.EDM_PLAYGROUND_V2_5))

    def test_explicit_scheduler_ignores_sampler(self):
        self.assertEqual(resolve_scheduler('lcm', 'karras'), ResolvedScheduler('karras'))


class TestAutomaticScheduler(unittest.TestCase):
    def test_lcm_sampler_gets_lcm_patch_with_normal_spacing(self):
        self.assertEqual(resolve_scheduler('lcm', AUTOMATIC_SCHEDULER),
                         ResolvedScheduler('normal', ModelSamplingPatch.LCM))

    def test_tcd_sampler_gets_tcd_patch(self):
        self.assertEqual(resolve_scheduler('tcd', AUTOMATIC_SCHEDULER),
                         ResolvedScheduler('sgm_uniform', ModelSamplingPatch.TCD))

    def test_karras_default_samplers(self):
        for sampler in ('dpmpp_2m', 'dpmpp_sde', 'dpmpp_sde_gpu', 'dpmpp_2s_ancestral',
                        'dpm_2', 'dpm_2_ancestral', 'restart'):
            with self.subTest(sampler=sampler):
                self.assertEqual(resolve_scheduler(sampler, AUTOMATIC_SCHEDULER),
                                 ResolvedScheduler('karras'))

    def test_exponential_default_samplers(self):
        for sampler in ('dpmpp_2m_sde', 'dpmpp_2m_sde_gpu', 'dpmpp_3m_sde', 'dpmpp_3m_sde_gpu'):
            with self.subTest(sampler=sampler):
                self.assertEqual(resolve_scheduler(sampler, AUTOMATIC_SCHEDULER),
                                 ResolvedScheduler('exponential'))

    def test_samplers_without_a_default_fall_back_to_normal(self):
        for sampler in ('euler', 'euler_ancestral', 'heun', 'lms', 'ddim', 'uni_pc', 'not_a_sampler'):
            with self.subTest(sampler=sampler):
                self.assertEqual(resolve_scheduler(sampler, AUTOMATIC_SCHEDULER),
                                 ResolvedScheduler('normal'))

    def test_never_resolves_to_itself(self):
        from modules.flags import sampler_list
        for sampler in sampler_list:
            with self.subTest(sampler=sampler):
                self.assertNotEqual(resolve_scheduler(sampler, AUTOMATIC_SCHEDULER).sigma_schedule,
                                    AUTOMATIC_SCHEDULER)

    def test_automatic_is_offered_in_the_scheduler_list(self):
        from modules.flags import scheduler_list
        self.assertIn(AUTOMATIC_SCHEDULER, scheduler_list)


if __name__ == '__main__':
    unittest.main()
