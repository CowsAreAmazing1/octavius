from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..data_management.conventions import OctaviusConfig
    from ..data_management import SimulationData

# other packages
import numpy as np
from astropy import units as u


# internal imports
from ..photometry.photometry_helpers import (
    DUST_CURVE_IDX,
    KERNEL_INT_MAP,
    LOS_AXIS_MAP,
    DustData,
    FilterData,
    GasData,
    PhotometryConstants,
    SSPData,
    StarData,
    build_interpolation_table,
    extinct_madau,
)
from ..photometry.photometry_tables import read_photometry_table
from ..photometry.properties_photometry import (
    _build_dust_curves,
    _build_filter_transmissions,
    _prepare_galaxy_quantities,
)
from .ifu_computations import compute_ifu_photometric_properties, test_rotated_gas_star_positions

from ..log import get_logger

logger=  get_logger()

def ifu_photometry(
    simulation_data: SimulationData,
    config: OctaviusConfig,
    group_index: int,
    grid_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Top-level executor for photometry.
    Only one galaxy is passed in here, thouhg all types stay multi-galaxy
    """
    if "galaxies" not in simulation_data.groups:
        logger.info("Skipping photometry: no galaxies found.")
        return
    logger.info("Preparing photometry data.")

    assert config.photometry_table_path is not None
    photometry_table = read_photometry_table(table_path=config.photometry_table_path)
    constants = simulation_data.constants
    sim = simulation_data.simulation
    kernel_table = build_interpolation_table(
        n_bins=config.interpolation_bins, kernel_type=KERNEL_INT_MAP[config.kernel_type]
    )
    los_axis = LOS_AXIS_MAP[config.viewing_axis]

    # construct dust curves
    wavelengths = photometry_table.wavelengths
    n_wavelengths = len(wavelengths)
    dust_curves = _build_dust_curves(wavelengths=wavelengths, n_wavelengths=n_wavelengths, alpha=config.power_law_alpha)

    # construct delta_nu (c/lambda**2 * bin width)
    wavelengths_cm = wavelengths * u.angstrom.to(u.cm)  # convert to CGS
    delta_lambda = np.gradient(wavelengths_cm)
    delta_nu = (constants.C_CGS / wavelengths_cm**2) * delta_lambda

    # metal column density -> stellar A_v conversion factor
    Z_col_to_A_v = (
        constants.M_SUN_G
        * constants.X_H
        * (1 + sim.redshift) ** 2
        / (constants.KPC_CM**2 * constants.PROTON_MASS_G * constants.AV_TO_NH * constants.Z_SUN_WATSON)
    )

    # precompute cosmic extinction (Madau 1995): ssp table is in rest frame so shift
    madau_transmission = extinct_madau(wavelengths=wavelengths * (1.0 + sim.redshift), redshift=sim.redshift)

    # prefactor for absolute magnitude flux (10pc)
    flux_factor_abs = constants.L_SUN_CGS / (4.0 * np.pi * (10.0 * constants.PC_CM) ** 2)
    # prefactor for apparent magnitude flux (luminosity distance)
    if sim.redshift < 1e-10:
        flux_factor_app = flux_factor_abs
        logger.debug(
            "Snapshot is at z = 0; apparent magnitudes are equal to absolute magnitudes as luminosity distance is zero."
        )
    else:
        flux_factor_app = (
            constants.L_SUN_CGS
            / (4.0 * np.pi * sim.cosmology.luminosity_distance(sim.redshift).to("cm").value ** 2)
            * (1.0 + sim.redshift)
        )  # apparent magnitude is computed by blueshifting band; correct for corresponding (1+z) flux reduction

    # UV bounds
    uv_start_idx = np.searchsorted(wavelengths, 1500.0)
    uv_end_idx = np.searchsorted(wavelengths, 3000.0)

    # galaxy data
    galaxies = simulation_data.groups["galaxies"]
    gal_com_pos = galaxies["com_pos_baryon"]
    gal_ssfr, gal_Z = _prepare_galaxy_quantities(
        galaxies=galaxies, Z_sun=constants.Z_SUN_ASPLUND
    )  # REVIEW: asplund metallicity is inherited convention
    star_offsets, star_idx = galaxies.get_particle_csr(ptype="star")
    gas_offsets, gas_idx = galaxies.get_particle_csr(ptype="gas")

    # filter data transmission coefficients [0, 1] + normalisations for the apparent and absolute magnitude integrands
    transmission_weighted_abs, transmission_norm_abs, transmission_weighted_app, transmission_norm_app = (
        _build_filter_transmissions(
            wavelengths=wavelengths,
            n_wavelengths=n_wavelengths,
            delta_nu=delta_nu,
            phot_table=photometry_table,
            bands=config.bands,
            redshift=sim.redshift,
        )
    )

    # build namedtuples
    stars = simulation_data.particles["star"]
    star_data = StarData(
        pos=stars["pos"],
        vel=stars["vel"],
        mass=stars["mass"],
        age=stars["age"],
        metallicity=stars["metallicity"],
        offsets=star_offsets,
        idx_sorted=star_idx,
    )

    # ascertain whether to include dust
    gas = simulation_data.particles["gas"]
    use_dust = config.use_dust and ("dust_mass" in gas.columns)  # both flags have to pass

    if use_dust:
        dust_mass = gas["dust_mass"]
        dust_metallicity = np.ones(shape=len(gas), dtype=np.float64)
        logger.debug("Using dust from snapshot.")
    else:
        dust_mass = gas["mass"]
        dust_metallicity = gas["metallicity"]
        logger.debug("Computing dust from Li (2019) relation.")

    gas_data = GasData(
        pos=gas["pos"],
        smoothing_lengths=gas["smoothing_length"],
        dust_mass=dust_mass,
        metallicity=dust_metallicity,
        offsets=gas_offsets,
        idx_sorted=gas_idx,
    )

    ssp_data = SSPData(
        spectra=photometry_table.spectra,
        mass_remaining=photometry_table.mass_remaining,
        ages=photometry_table.ages,
        metallicities=photometry_table.metallicities,
    )

    if "_rotation_matrices" in galaxies.columns:
        use_rotation = True
        rotation_matrices = galaxies["_rotation_matrices"]
    else:
        use_rotation = False
        rotation_matrices = np.zeros((0, 3, 3))

    phot_constants = PhotometryConstants(
        split_age=config.split_age,
        los_axis=los_axis,
        c_kms=constants.C_KMS,
        boxsize=sim.boxsize,
        redshift=sim.redshift,
        mw_dust_to_metal=constants.MW_DUST_TO_METAL,
        Z_sun=constants.Z_SUN_ASPLUND,  # 0.0134
        Z_col_to_A_v=Z_col_to_A_v,
        use_cosmic_ext=config.use_cosmic_extinction,
        use_dust=use_dust,
        use_rotation=use_rotation,
        keep_spectra=config._keep_spectra,  # use for standalone photometry only
        rotation_matrices=rotation_matrices,
    )

    dust_data = DustData(
        dust_curves=dust_curves,
        dust_law_idx=DUST_CURVE_IDX[config.extinction_law],
        gal_ssfr=gal_ssfr,
        gal_Z=gal_Z,
    )

    filter_data = FilterData(
        transmission_weighted_abs=transmission_weighted_abs,
        transmission_norm_abs=transmission_norm_abs,
        transmission_weighted_app=transmission_weighted_app,
        transmission_norm_app=transmission_norm_app,
        flux_factor_abs=flux_factor_abs,
        flux_factor_app=flux_factor_app,
    )

    logger.info(f"Computing IFU photometric properties for galaxy: {group_index}")
    # (
    #     mag_abs,
    #     mag_abs_nodust,
    #     mag_app,
    #     mag_app_nodust,
    #     luminosity_fir,
    #     beta,
    #     beta_nodust,
    #     spectra_dust,
    #     spectra_nodust,
    # ) = compute_ifu_photometric_properties(
    #     star_data=star_data,
    #     gas_data=gas_data,
    #     ssp_data=ssp_data,
    #     filter_data=filter_data,
    #     dust_data=dust_data,
    #     phot_constants=phot_constants,
    #     gal_com_pos=gal_com_pos,
    #     n_galaxies=galaxies.n_groups,
    #     delta_nu=delta_nu,
    #     wavelengths=wavelengths,
    #     uv_start_idx=uv_start_idx,
    #     uv_end_idx=uv_end_idx,
    #     madau_transmission=madau_transmission,
    #     kernel_table=kernel_table,
    # )

    ( # temporary call site for only the spectra
        spectra_dust,
        spectra_nodust,
        x_coordinates,
        y_coordinates,
    ) = compute_ifu_photometric_properties(
        star_data=star_data,
        gas_data=gas_data,
        ssp_data=ssp_data,
        filter_data=filter_data,
        dust_data=dust_data,
        phot_constants=phot_constants,
        gal_com_pos=gal_com_pos,
        delta_nu=delta_nu,
        wavelengths=wavelengths,
        uv_start_idx=uv_start_idx,
        uv_end_idx=uv_end_idx,
        madau_transmission=madau_transmission,
        kernel_table=kernel_table,
        grid_shape=grid_shape,
    )

    results: dict[str, np.ndarray] = {}

    # for band_idx, band_name in enumerate(config.bands):
    #     results[f"mag_abs_{band_name}"] = mag_abs[:, band_idx]
    #     results[f"mag_abs_nodust_{band_name}"] = mag_abs_nodust[:, band_idx]
    #     results[f"mag_app_{band_name}"] = mag_app[:, band_idx]
    #     results[f"mag_app_nodust_{band_name}"] = mag_app_nodust[:, band_idx]

    # results["luminosity_fir"] = luminosity_fir
    # results["beta"] = beta
    # results["beta_nodust"] = beta_nodust
    
    results["spectra"] = spectra_dust
    results["spectra_nodust"] = spectra_nodust
    results["wavelengths"] = wavelengths

    galaxies.write_batch(results=results)  # use write_batch for shape checking

    logger.info(f"Successfully computed IFU photometric properties for galaxy: {group_index}")
    return x_coordinates, y_coordinates


def test_star_gas_pos(
    simulation_data: SimulationData, config: OctaviusConfig
) -> tuple[np.ndarray, np.ndarray, int, int, float, float, float]:
    logger.info("Preparing photometry data.")

    assert config.photometry_table_path is not None
    constants = simulation_data.constants
    sim = simulation_data.simulation
    los_axis = LOS_AXIS_MAP[config.viewing_axis]

    # metal column density -> stellar A_v conversion factor
    Z_col_to_A_v = (
        constants.M_SUN_G
        * constants.X_H
        * (1 + sim.redshift) ** 2
        / (constants.KPC_CM**2 * constants.PROTON_MASS_G * constants.AV_TO_NH * constants.Z_SUN_WATSON)
    )


    # galaxy data
    galaxies = simulation_data.groups["galaxies"]
    gal_com_pos = galaxies["com_pos_baryon"]

    star_offsets, star_idx = galaxies.get_particle_csr(ptype="star")
    gas_offsets, gas_idx = galaxies.get_particle_csr(ptype="gas")


    # build namedtuples
    stars = simulation_data.particles["star"]
    star_data = StarData(
        pos=stars["pos"],
        vel=stars["vel"],
        mass=stars["mass"],
        age=stars["age"],
        metallicity=stars["metallicity"],
        offsets=star_offsets,
        idx_sorted=star_idx,
    )

    # ascertain whether to include dust
    gas = simulation_data.particles["gas"]
    use_dust = config.use_dust and ("dust_mass" in gas.columns)  # both flags have to pass

    if use_dust:
        dust_mass = gas["dust_mass"]
        dust_metallicity = np.ones(shape=len(gas), dtype=np.float64)
        logger.debug("Using dust from snapshot.")
    else:
        dust_mass = gas["mass"]
        dust_metallicity = gas["metallicity"]
        logger.debug("Computing dust from Li (2019) relation.")

    gas_data = GasData(
        pos=gas["pos"],
        smoothing_lengths=gas["smoothing_length"],
        dust_mass=dust_mass,
        metallicity=dust_metallicity,
        offsets=gas_offsets,
        idx_sorted=gas_idx,
    )

    rotation_matrices = galaxies["_rotation_matrices"]

    phot_constants = PhotometryConstants(
        split_age=config.split_age,
        los_axis=los_axis,
        c_kms=constants.C_KMS,
        boxsize=sim.boxsize,
        redshift=sim.redshift,
        mw_dust_to_metal=constants.MW_DUST_TO_METAL,
        Z_sun=constants.Z_SUN_ASPLUND,  # 0.0134
        Z_col_to_A_v=Z_col_to_A_v,
        use_cosmic_ext=config.use_cosmic_extinction,
        use_dust=use_dust,
        use_rotation=True,
        keep_spectra=config._keep_spectra,  # use for standalone photometry only
        rotation_matrices=rotation_matrices,
    )

    logger.info(f"Computing photometric properties for galaxies: {galaxies.n_groups:,} members")
    return test_rotated_gas_star_positions(
        star_data=star_data,
        gas_data=gas_data,
        phot_constants=phot_constants,
        gal_com_pos=gal_com_pos,
    )
