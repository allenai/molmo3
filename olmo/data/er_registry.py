"""Task names for the ER datasets, resolved by ``get_dataset_config_by_name``.

ER names must not collide with a name ``get_dataset_config_by_name`` matches earlier;
``assert_no_upstream_collisions()`` checks this.
"""
import logging
from typing import Callable, Dict

# Not an ER source: the seeded row-subset wrapper used to subsample ER sources. Imported here so
# `dataset/RandomSubset` is in the polymorphic registry wherever the ER names
# are, and a saved config that nests it resolves.
import olmo.data.random_subset  # noqa: F401
from olmo.registry import registry

log = logging.getLogger(__name__)

_REGISTERED = False


def _dataset_builders() -> Dict[str, Callable]:
    """Task name -> zero-arg builder returning a BaseDatasetConfig.

    Task names match molmo2's.
    """
    from olmo.data.er_benchmarks import BlinkRelativeDepthConfig, CausalSpatialConfig, CVBenchConfig, EmbSpatialConfig, ErqaConfig, MindCubeConfig, PioS3Config, PointMotionBenchConfig, PointItOutConfig, RefSpatialBenchConfig, RoboSpatialHomeConfig, SATConfig, ShareRobotVConfig, TraceSpatialBench3DConfig, TraceSpatialBenchConfig, VABenchPConfig, VABenchVConfig, Where2PlaceConfig

    builders: Dict[str, Callable] = {
        # --- eval: multiple choice ------------------------------------------
        "embspatial": EmbSpatialConfig,
        "erqa": ErqaConfig,
        "sat": lambda: SATConfig(subset="test"),
        "sat_synthetic_val": lambda: SATConfig(subset="val"),
        # `mindcube_full` rather than `mindcube`: get_dataset.py routes
        # `mindcube` / `mindcube_tiny` to MindCubeBenchConfig
        # (olmo/data/spatial_benchmarks.py) before reaching these names.
        "mindcube_full": lambda: MindCubeConfig(subset="full"),
        "mindcube_tinybench": lambda: MindCubeConfig(subset="tinybench"),
        "cv_bench": CVBenchConfig,
        # BLINK Relative-Depth only. Not a collision with "blink", which is all
        # 14 subsets under a different evaluator.
        "blink_relative_depth": BlinkRelativeDepthConfig,
        # --- eval: pointing (point-in-region) -------------------------------
        # The bare name is the "Point to ..." prompt; the release's own
        # directive-bearing question is `_directive`.
        "where2place": Where2PlaceConfig,
        "where2place_ma2": lambda: Where2PlaceConfig(ma2_prompt=True),
        "where2place_nodirective": lambda: Where2PlaceConfig(strip_directive=True),
        "where2place_directive": lambda: Where2PlaceConfig(directive_prompt=True),
        "vabench_p": VABenchPConfig,
        # PIO-S1 / PIO-S2 with PointItOutConfig's per-stage default: S1 "Point
        # to {lang}." (article lower-cased), S2 the official lead alone, no note
        # or footer on either. `_official` runs prompts/molmo.txt verbatim,
        # `_ours` our older wrapper.
        "point_it_out": lambda: PointItOutConfig(stage="s1s2"),
        "point_it_out_s1": lambda: PointItOutConfig(stage="s1"),
        "point_it_out_s2": lambda: PointItOutConfig(stage="s2"),
        "point_it_out_official": lambda: PointItOutConfig(
            stage="s1s2", official_lead=True, no_abstain=True, footer=True),
        "point_it_out_s1_official": lambda: PointItOutConfig(
            stage="s1", official_lead=True, no_abstain=True, footer=True),
        "point_it_out_s2_official": lambda: PointItOutConfig(
            stage="s2", official_lead=True, no_abstain=True, footer=True),
        "point_it_out_ours": lambda: PointItOutConfig(
            stage="s1s2", official_lead=False, no_abstain=False, footer=False),
        "point_it_out_s1_ours": lambda: PointItOutConfig(
            stage="s1", official_lead=False, no_abstain=False, footer=False),
        "point_it_out_s2_ours": lambda: PointItOutConfig(
            stage="s2", official_lead=False, no_abstain=False, footer=False),
        # The other six cells of the 2x2x2 over the template's three pieces
        # (PointItOutConfig: official_lead x no_abstain x footer; every flag
        # spelled out, since a bare config is the per-stage default). Protocol
        # variants. `point_it_out_s2_lead` renders
        # exactly the S2 default prompt.
        "point_it_out_s1_noabstain": lambda: PointItOutConfig(
            stage="s1", official_lead=False, no_abstain=True, footer=False),
        "point_it_out_s2_noabstain": lambda: PointItOutConfig(
            stage="s2", official_lead=False, no_abstain=True, footer=False),
        "point_it_out_s1_footer": lambda: PointItOutConfig(
            stage="s1", official_lead=False, no_abstain=False, footer=True),
        "point_it_out_s2_footer": lambda: PointItOutConfig(
            stage="s2", official_lead=False, no_abstain=False, footer=True),
        "point_it_out_s1_noabstain_footer": lambda: PointItOutConfig(
            stage="s1", official_lead=False, no_abstain=True, footer=True),
        "point_it_out_s2_noabstain_footer": lambda: PointItOutConfig(
            stage="s2", official_lead=False, no_abstain=True, footer=True),
        "point_it_out_s1_lead": lambda: PointItOutConfig(
            stage="s1", official_lead=True, no_abstain=False, footer=False),
        "point_it_out_s2_lead": lambda: PointItOutConfig(
            stage="s2", official_lead=True, no_abstain=False, footer=False),
        "point_it_out_s1_official_nofooter": lambda: PointItOutConfig(
            stage="s1", official_lead=True, no_abstain=True, footer=False),
        "point_it_out_s2_official_nofooter": lambda: PointItOutConfig(
            stage="s2", official_lead=True, no_abstain=True, footer=False),
        "point_it_out_s1_lead_footer": lambda: PointItOutConfig(
            stage="s1", official_lead=True, no_abstain=False, footer=True),
        "point_it_out_s2_lead_footer": lambda: PointItOutConfig(
            stage="s2", official_lead=True, no_abstain=False, footer=True),
        # --- eval: traces ---------------------------------------------------
        "vabench_v": VABenchVConfig,
        "sharerobot_v": ShareRobotVConfig,
        "tracespatial_bench": TraceSpatialBenchConfig,
        "tracespatial_bench_3d": TraceSpatialBench3DConfig,
        # PIO-S3 (Point-It-Out stage 3, ER1.5 kit protocol): generation-only
        # in-loop (judged=0); the judge is not included
        "pio_s3": PioS3Config,
    }
    for subset in CausalSpatialConfig.SUBSETS:
        builders[f"causal_spatial_{subset}"] = (
            lambda subset=subset: CausalSpatialConfig(subset=subset))
    # RefSpatial-Bench and RoboSpatial-Home context: since 2026-10-28 the
    # plain names render the "Point to ..." request (the old `_point`), and
    # the release's own question with the deprecated tuple answer-format
    # directive is the opt-in `_directive`. `_nodirective` deletes only that
    # sentence, keeping the release wording; `_ma2` is the MolmoAct2
    # paper-time prompt. RoboSpatial's yes/no subsets have no variants.
    for subset in RefSpatialBenchConfig.SUBSETS:
        builders[f"refspatial_bench_{subset}"] = (
            lambda subset=subset: RefSpatialBenchConfig(subset=subset))
        builders[f"refspatial_bench_{subset}_ma2"] = (
            lambda subset=subset: RefSpatialBenchConfig(subset=subset, ma2_prompt=True))
        builders[f"refspatial_bench_{subset}_nodirective"] = (
            lambda subset=subset: RefSpatialBenchConfig(
                subset=subset, strip_directive=True))
        builders[f"refspatial_bench_{subset}_directive"] = (
            lambda subset=subset: RefSpatialBenchConfig(
                subset=subset, directive_prompt=True))
    for subset in RoboSpatialHomeConfig.SUBSETS:
        builders[f"robospatial_home_{subset}"] = (
            lambda subset=subset: RoboSpatialHomeConfig(subset=subset))
    # the yes/no subsets as a two-option a_okvqa_mc, directive dropped / kept
    # (protocol variants, 2026-10-31; see the class docstring)
    for subset in ("configuration", "compatibility"):
        builders[f"robospatial_home_{subset}_mc"] = (
            lambda subset=subset: RoboSpatialHomeConfig(subset=subset, mc_prompt=True))
    builders["robospatial_home_configuration_mc_directive"] = (
        lambda: RoboSpatialHomeConfig(
            subset="configuration", mc_prompt=True, mc_keep_directive=True))
    # Since 2026-11-01 the bare compatibility name IS MC + directive (what
    # `_mc_directive` was); the old vqa2: short-answer question is `_sa`.
    builders["robospatial_home_compatibility"] = (
        lambda: RoboSpatialHomeConfig(
            subset="compatibility", mc_prompt=True, mc_keep_directive=True))
    builders["robospatial_home_compatibility_sa"] = (
        lambda: RoboSpatialHomeConfig(subset="compatibility"))
    # PointMotionBench 3D trajectory forecasting (video + history tracks), the
    # eval_er.py `er_pmb` group
    for subset in PointMotionBenchConfig.SUBSETS:
        builders[f"pointmotionbench_{subset}"] = (
            lambda subset=subset: PointMotionBenchConfig(subset=subset))
    builders["robospatial_home_context_ma2"] = (
        lambda: RoboSpatialHomeConfig(subset="context", ma2_prompt=True))
    builders["robospatial_home_context_nodirective"] = (
        lambda: RoboSpatialHomeConfig(subset="context", strip_directive=True))
    builders["robospatial_home_context_directive"] = (
        lambda: RoboSpatialHomeConfig(subset="context", directive_prompt=True))
    return builders


def get_er_dataset_config(dataset_name: str):
    """Return the ER dataset config for ``dataset_name``, or None if not an ER task.

    This is what ``get_dataset_config_by_name`` calls, so ER tasks resolve from every entry
    point. Most names are generated from the configs' ``SUBSETS``.
    """
    builder = _dataset_builders().get(dataset_name)
    return None if builder is None else builder()


def assert_no_upstream_collisions():
    """Fail loudly if an ER task name is already resolvable upstream.

    The registry is a *fallback* inside ``get_dataset_config_by_name``: an
    upstream branch matching the same string wins silently, which would
    evaluate the wrong data under an ER task name. Better to crash than to
    report a number for the wrong dataset.

    MUST be called before ``register_er_datasets()`` -- afterwards every ER
    name resolves through the registry itself and every name looks like a
    collision. ``register_er_datasets`` calls this in the right order; that is
    the only intended entry point.
    """
    from olmo.data.get_dataset import get_dataset_config_by_name

    collisions = []
    for name in _dataset_builders():
        try:
            get_dataset_config_by_name(name)
        except NotImplementedError:
            continue  # unknown upstream, which is what we want
        except Exception:
            # Resolvable upstream but failed for another reason (missing data,
            # bad split); still a name collision.
            collisions.append(name)
        else:
            collisions.append(name)
    if collisions:
        raise RuntimeError(
            f"ER task names already resolve upstream (they would be shadowed): {collisions}")


def register_er_datasets(check_collisions=True):
    global _REGISTERED
    if _REGISTERED:
        return
    if check_collisions:
        assert_no_upstream_collisions()
    for name, builder in _dataset_builders().items():
        key = f"dataset/{name}"
        if key in registry.list():
            continue  # registry.register raises on duplicates
        registry.register(key, builder)
    _REGISTERED = True
    log.debug("Registered ER datasets")


# Deliberately NOT calling register_er_datasets() at import time any more.
# get_dataset_config_by_name calls get_er_dataset_config directly, so the names
# resolve without this module having been imported first -- and auto-registering
# here would make get_dataset -> er_registry -> get_dataset circular, since
# assert_no_upstream_collisions imports get_dataset. The function is kept for
# anyone who still wants the names in olmo/registry.py.
