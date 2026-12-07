
# other packages
import numpy as np
from numba import njit
from numpy.core.numeric import signedinteger

# internal imports
from ..photometry.photometry_computations import apply_extinction_law, _compute_doppler_shift
from ..photometry.photometry_helpers import (
    DustData,
    FilterData,
    GasData,
    PhotometryConstants,
    SSPData,
    StarData,
    interpolate_ssp,
)
from ..utils import unwrap_positions


@njit(cache=True, parallel=True)
def compute_ifu_photometric_properties(
    # namedtuple data containers
    star_data: StarData,
    gas_data: GasData,
    ssp_data: SSPData,
    filter_data: FilterData,
    dust_data: DustData,
    phot_constants: PhotometryConstants,
    gal_com_pos: np.ndarray,
    # uv slope/fir luminosity quantities
    delta_nu: np.ndarray,
    wavelengths: np.ndarray,
    uv_start_idx: int | signedinteger,
    uv_end_idx: int | signedinteger,
    # misc
    madau_transmission: np.ndarray,
    kernel_table: np.ndarray,
    grid_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Runs all photometric property computations for galaxies in parallel. Returns:

    - mag_abs: (n_galaxies) absolute AB magnitudes
    - mag_abs_nodust: (n_galaxies) absolute AB magnitudes (no dust correction)
    - mag_app: (n_galaxies) apparent AB magnitudes
    - mag_app_nodust: (n_galaxies) apparent AB magnitudes (no dust correction)
    - luminosity_fir: (n_galaxies) dust-reprocessed luminosities
    - beta: uv slope
    - beta_nodust: uv slope (no dust correction)
    - out_spectra_dust: the spectrum with dust attenuation (only if spectra flag is enabled)
    - out_spectra_nodust: the spectrum with no dust attenuation (only if spectra flag is enabled)
    """
    n_bands = len(filter_data.transmission_norm_abs)
    n_wavelengths = len(wavelengths)
    log_wavelengths = np.log10(wavelengths)
    log_ages = np.log10(np.maximum(star_data.age, 1e-9)) + 9  # log10(age [Gyr]), floor age of 1 yr
    log_split_age = np.log10(phot_constants.split_age)  # config value is defined in Gyr
    star_log_metallicities = np.log10(star_data.metallicity)

    # this only works on single galaxies
    gal_idx = 0

    los_axis = phot_constants.los_axis
    ax0 = (los_axis + 1) % 3
    ax1 = (los_axis + 2) % 3
    
    # index mapping
    gas_start = gas_data.offsets[gal_idx]
    gas_end = gas_data.offsets[gal_idx + 1]
    gas_slice = gas_data.idx_sorted[gas_start:gas_end]
    smoothing_lengths = gas_data.smoothing_lengths[gas_slice]

    star_start = star_data.offsets[gal_idx]
    star_end = star_data.offsets[gal_idx + 1]
    star_slice = star_data.idx_sorted[star_start:star_end]
    
    if gas_end - gas_start == 0:
        raise ValueError(f"galaxy {gal_idx} has no gas particles")
    

    # optional rotation matrices
    if phot_constants.use_rotation:
        rot = phot_constants.rotation_matrices[gal_idx]
        star_pos = star_data.pos[star_slice] @ rot.T
        star_vel_los = (star_data.vel[star_slice] @ rot.T)[:, phot_constants.los_axis]
        com_pos = gal_com_pos[gal_idx] @ rot.T
        gas_pos = gas_data.pos[gas_slice] @ rot.T
    else:
        star_pos = star_data.pos[star_slice]
        star_vel_los = star_data.vel[star_slice, phot_constants.los_axis]
        com_pos = gal_com_pos[gal_idx]
        gas_pos = gas_data.pos[gas_slice]
    
    # assuming these position arrays are copied slices - NOTE: not sure how this works in python
    boxsize = phot_constants.boxsize
    unwrap_positions(positions=star_pos, centre=com_pos, boxsize=boxsize)
    unwrap_positions(positions=gas_pos, centre=com_pos, boxsize=boxsize)
    
    # Keep the gas lookup grid tied to smoothing lengths, independent of output pixels
    (
        sort_order,
        cell_offsets,
        n_cells_x, 
        n_cells_y, 
        origin_x, 
        origin_y,
        inv_cell_width
    ) = build_grid(
        gas_pos,
        smoothing_lengths,
        ax0,
        ax1
    )

    # grid_shape is set to (0, 0) if no shape is specified by the user
    output_nx = grid_shape[0] if grid_shape[0] > 0 else n_cells_x
    output_ny = grid_shape[1] if grid_shape[1] > 0 else n_cells_y
    star_cell_map, x_coordinates, y_coordinates = (
        build_output_grid(
            star_pos=star_pos,
            fallback_pos=gas_pos,
            axes=(ax0, ax1),
            n_cells=(output_nx, output_ny),
            centre=com_pos,
            fallback_cell_width=1.0 / inv_cell_width,
        )
    )

    # make allocations for outputs (per galaxy cause grid shapes can differ)
    mag_abs =        np.full(shape=(output_nx, output_ny, n_bands), fill_value=np.nan)
    mag_abs_nodust = np.full(shape=(output_nx, output_ny, n_bands), fill_value=np.nan)
    mag_app =        np.full(shape=(output_nx, output_ny, n_bands), fill_value=np.nan)
    mag_app_nodust = np.full(shape=(output_nx, output_ny, n_bands), fill_value=np.nan)
    # luminosity_fir =           np.full(shape=n_galaxies, fill_value=np.nan)
    # beta =                     np.full(shape=n_galaxies, fill_value=np.nan)
    # beta_nodust =              np.full(shape=n_galaxies, fill_value=np.nan)
    
    # assuming user would always want to keep the spectra here?
    spectrum_dust = np.empty(shape=(output_nx, output_ny, n_wavelengths), dtype=np.float64)
    spectrum_nodust = np.empty(shape=(output_nx, output_ny, n_wavelengths), dtype=np.float64)

    # extinction curve depends only on galaxy-wide values, so this is the same for all grid cells
    extinction_curve = np.empty(shape=(n_wavelengths))

    # misc
    neighbour_offsets = np.array(  # for dust cells
        [(dx, dy) for dx in range(-1, 2) for dy in range(-1, 2)],
        dtype=np.int64,
    )
    dtm_slope = -0.104 * phot_constants.redshift + 0.97  # for nodust Li 2019 branch
    dtm_intercept = -0.059 * phot_constants.redshift + 0.005

    # dust extinction/attenutation
    apply_extinction_law(
        out_curve=extinction_curve,
        log_ssfr=dust_data.gal_ssfr[gal_idx],
        log_Z_solar=dust_data.gal_Z[gal_idx],
        dust_curves=dust_data.dust_curves,
        dust_law=dust_data.dust_law_idx,
    )
    
    # compute metal column density, using the precomputed grid
    Z_col = compute_ifu_metal_column_densities(
        star_pos=star_pos,
        gas_pos=gas_pos,
        gas_mass=gas_data.dust_mass[gas_slice],
        gas_metallicity=gas_data.metallicity[gas_slice],
        smoothing_lengths=smoothing_lengths,
        sort_order=sort_order,
        cell_offsets=cell_offsets,
        n_cells=(n_cells_x, n_cells_y),
        origin=(origin_x, origin_y),
        inv_cell_width=inv_cell_width,
        neighbour_offsets=neighbour_offsets,
        kernel_table=kernel_table,
        axes=(los_axis, ax0, ax1)
    )

    # convert metal column density -> A_v
    star_A_v = np.empty(shape=len(Z_col), dtype=np.float64)
    star_A_v[:] = Z_col * phot_constants.Z_col_to_A_v

    # Li et al. 2019 correction (https://arxiv.org/pdf/1906.09277)
    # this is ported from Caesar cyloser, I am unsure where their coefficients come from, but I have assumed they are correct
    if not phot_constants.use_dust:
        for s in range(len(star_A_v)):
            if Z_col[s] > 0.0:
                z_solar = Z_col[s] / phot_constants.Z_sun  # normalise
                dtm = 10.0 ** (dtm_slope * np.log10(z_solar) + dtm_intercept)

                if dtm < phot_constants.mw_dust_to_metal:
                    star_A_v[s] *= dtm / phot_constants.mw_dust_to_metal

    compute_ifu_spectrum(
        star_masses=star_data.mass[star_slice],
        log_star_ages=log_ages[star_slice],
        log_star_metallicities=star_log_metallicities[star_slice],
        star_los_velocities=star_vel_los,
        star_A_v=star_A_v,
        attenuation_curve=extinction_curve,
        ssp_spectra=ssp_data.spectra,
        ssp_ages=ssp_data.ages,
        ssp_metallicities=ssp_data.metallicities,
        ssp_mass_remaining=ssp_data.mass_remaining,
        wavelengths=wavelengths,
        c_kms=phot_constants.c_kms,
        log_split_age=log_split_age,
        star_cell_map=star_cell_map,
        out_spectrum_dust=spectrum_dust,
        out_spectrum_nodust=spectrum_nodust,
    )

    # # absolute magnitudes
    # for band in range(n_bands):
    #     mag_abs[gal_idx, band] = compute_ab_magnitude(
    #         spectrum=spectrum_dust,
    #         transmission_weighted=filter_data.transmission_weighted_abs[band],
    #         transmission_norm=filter_data.transmission_norm_abs[band],
    #         flux_factor=filter_data.flux_factor_abs,
    #     )
    #     mag_abs_nodust[gal_idx, band] = compute_ab_magnitude(
    #         spectrum=spectrum_nodust,
    #         transmission_weighted=filter_data.transmission_weighted_abs[band],
    #         transmission_norm=filter_data.transmission_norm_abs[band],
    #         flux_factor=filter_data.flux_factor_abs,
    #     )

    # # apply cosmic extinction if desired (Madau 1995)
    # if phot_constants.use_cosmic_ext:
    #     spectrum_dust_app = spectrum_dust * madau_transmission
    #     spectrum_nodust_app = spectrum_nodust * madau_transmission
    # else:
    #     spectrum_dust_app = spectrum_dust
    #     spectrum_nodust_app = spectrum_nodust

    # # apparent magnitudes
    # for band in range(n_bands):
    #     mag_app[gal_idx, band] = compute_ab_magnitude(
    #         spectrum=spectrum_dust_app,
    #         transmission_weighted=filter_data.transmission_weighted_app[band],
    #         transmission_norm=filter_data.transmission_norm_app[band],
    #         flux_factor=filter_data.flux_factor_app,
    #     )
    #     mag_app_nodust[gal_idx, band] = compute_ab_magnitude(
    #         spectrum=spectrum_nodust_app,
    #         transmission_weighted=filter_data.transmission_weighted_app[band],
    #         transmission_norm=filter_data.transmission_norm_app[band],
    #         flux_factor=filter_data.flux_factor_app,
    #     )

    # # dust-reprocessed luminosity
    # luminosity_fir[gal_idx] = compute_fir_luminosity(
    #     spectrum_dust=spectrum_dust,
    #     spectrum_nodust=spectrum_nodust,
    #     bin_weights=delta_nu,
    # )

    # # uv slope
    # beta[gal_idx] = compute_uv_slope(
    #     spectrum=spectrum_dust,
    #     log_wavelengths=log_wavelengths,
    #     uv_start_idx=uv_start_idx,
    #     uv_end_idx=uv_end_idx,
    # )
    # beta_nodust[gal_idx] = compute_uv_slope(
    #     spectrum=spectrum_nodust,
    #     log_wavelengths=log_wavelengths,
    #     uv_start_idx=uv_start_idx,
    #     uv_end_idx=uv_end_idx,
    # )

    # out_spectra_dust[gal_idx] = spectrum_dust
    # out_spectra_nodust[gal_idx] = spectrum_nodust
        
    return spectrum_dust, spectrum_nodust, x_coordinates, y_coordinates

    # return (
    #     mag_abs,
    #     mag_abs_nodust,
    #     mag_app,
    #     mag_app_nodust,
    #     luminosity_fir,
    #     beta,
    #     beta_nodust,
    #     out_spectra_dust,
    #     out_spectra_nodust,
    # )


@njit(cache=True)
def compute_ifu_spectrum(
    star_masses: np.ndarray,
    log_star_ages: np.ndarray,
    log_star_metallicities: np.ndarray,
    star_los_velocities: np.ndarray,
    star_A_v: np.ndarray,
    attenuation_curve: np.ndarray,
    ssp_spectra: np.ndarray,
    ssp_ages: np.ndarray,
    ssp_metallicities: np.ndarray,
    ssp_mass_remaining: np.ndarray,
    wavelengths: np.ndarray,
    c_kms: float,
    log_split_age: float,
    # grid data
    star_cell_map: list[tuple[int, int]],
    # output data
    out_spectrum_dust: np.ndarray,
    out_spectrum_nodust: np.ndarray,
) -> None:
    """
    Computes the spectrum for a galaxy from its individual stars; writes in-place to the two output arrays, for the cell each star is in.
    """
    n_wave = len(wavelengths)
    n_stars = len(star_masses)
    star_spectrum = np.empty(
        shape=n_wave, dtype=np.float64
    )  # this allocation is a bit expensive (every star in every galaxy x 5000)
    out_spectrum_dust[:] = 0.0  # we reuse the output arrays, so set them equal to zero at instantiation
    out_spectrum_nodust[:] = 0.0

    # NOTE: work in logspace for the whole loop
    for i in range(n_stars):
        log_star_age = log_star_ages[i]
        los_velocity = star_los_velocities[i]
        shift_factor = 1.0 + los_velocity / c_kms  # for doppler shift
        log_Z = log_star_metallicities[i]
        
        # slicing out_spectrum like spectrum[cx, cy, :] returns a standard 1D spectrum these functions are used to
        cx, cy = star_cell_map[i]

        # if stars are below split_age, we split its age into time bins
        if log_star_age < log_split_age:
            ratio = 10 ** (log_split_age - log_star_age)
            n_bins = min(int(ratio), 10)  # upper limit of ten bins for stars > split_age

            # this is called just for mass_remaining
            mass_remaining = interpolate_ssp(
                log_age=log_star_age,  # convert to log10(yr)
                log_Z=log_Z,
                age_grid=ssp_ages,
                Z_grid=ssp_metallicities,
                spectra=ssp_spectra,
                mass_remaining=ssp_mass_remaining,
                out_spectrum=star_spectrum,
            )
            formation_mass = star_masses[i] / mass_remaining
            split_mass = formation_mass / (2 * n_bins + 1)

            for j in range(-n_bins, n_bins + 1):
                # factor out age, take log, then addition
                sub_age_log_yr = log_star_age + np.log10(1.0 + j / (n_bins + 1))

                interpolate_ssp(  # discard the mass_remaining from here
                    log_age=sub_age_log_yr,
                    log_Z=log_Z,
                    age_grid=ssp_ages,
                    Z_grid=ssp_metallicities,
                    spectra=ssp_spectra,
                    mass_remaining=ssp_mass_remaining,
                    out_spectrum=star_spectrum,  # writes to this pre-allocated array
                )

                # doppler shift
                _compute_doppler_shift(
                    star_spectrum=star_spectrum,
                    wavelengths=wavelengths,
                    shift_factor=shift_factor,
                    A_v=star_A_v[i],
                    attenuation_curve=attenuation_curve,
                    mass=split_mass,
                    out_spectrum_dust=out_spectrum_dust[cx, cy, :],
                    out_spectrum_nodust=out_spectrum_nodust[cx, cy, :],
                )

        else:  # otherwise don't bother
            mass_remaining = interpolate_ssp(
                log_age=log_star_age,
                log_Z=log_Z,
                age_grid=ssp_ages,
                Z_grid=ssp_metallicities,
                spectra=ssp_spectra,
                mass_remaining=ssp_mass_remaining,
                out_spectrum=star_spectrum,
            )

            formation_mass = star_masses[i] / mass_remaining

            _compute_doppler_shift(
                star_spectrum=star_spectrum,
                wavelengths=wavelengths,
                shift_factor=shift_factor,
                A_v=star_A_v[i],
                attenuation_curve=attenuation_curve,
                mass=formation_mass,
                out_spectrum_dust=out_spectrum_dust[cx, cy, :],
                out_spectrum_nodust=out_spectrum_nodust[cx, cy, :],
            )


@njit(cache=True)
def build_output_grid(
    star_pos: np.ndarray,
    fallback_pos: np.ndarray,
    axes: tuple[int, int],
    n_cells: tuple[int, int],
    centre: np.ndarray,
    fallback_cell_width: float,
) -> tuple[
    list[tuple[int, int]],
    np.ndarray,
    np.ndarray,
]:
    """Build the output-pixel mapping and coordinates, spanning every star."""
    ax0, ax1 = axes
    n_cells_x, n_cells_y = n_cells

    positions = star_pos if len(star_pos) > 0 else fallback_pos
    min_x = np.min(positions[:, ax0])
    max_x = np.max(positions[:, ax0])
    min_y = np.min(positions[:, ax1])
    max_y = np.max(positions[:, ax1])

    if max_x == min_x:
        min_x -= fallback_cell_width * 0.5
        max_x += fallback_cell_width * 0.5
    if max_y == min_y:
        min_y -= fallback_cell_width * 0.5
        max_y += fallback_cell_width * 0.5

    inv_width_x = n_cells_x / (max_x - min_x)
    inv_width_y = n_cells_y / (max_y - min_y)

    star_cell_map: list[tuple[int, int]] = [(-1, -1)] * len(star_pos)
    for i in range(len(star_pos)):
        cx = int((star_pos[i, ax0] - min_x) * inv_width_x)
        cy = int((star_pos[i, ax1] - min_y) * inv_width_y)
        cx = min(max(cx, 0), n_cells_x - 1)
        cy = min(max(cy, 0), n_cells_y - 1)
        star_cell_map[i] = (cx, cy)

    x_coordinates = np.empty(n_cells_x, dtype=np.float64)
    y_coordinates = np.empty(n_cells_y, dtype=np.float64)
    for i in range(n_cells_x):
        x_coordinates[i] = min_x + (i + 0.5) / inv_width_x - centre[ax0]
    for i in range(n_cells_y):
        y_coordinates[i] = min_y + (i + 0.5) / inv_width_y - centre[ax1]

    return star_cell_map, x_coordinates, y_coordinates


@njit(cache=True)
def build_grid(
    gas_pos: np.ndarray,
    smoothing_lengths: np.ndarray,
    ax0: int,
    ax1: int,
) -> tuple[np.ndarray, np.ndarray, int, int, float, float, float]:
    """
    Taken from photometry_computations: build_dust_cell_list

    - sort_order: the indices to sort particles by cell (np.argsort)
    - cell_offsets: where each cell begins in the flat sorted array (classic csr offset)
    - n_cells_{x/y}: the number of cells in the orthogonal directions
    - origin_{x/y}: the origin of the cell list in the orthogonal directions
    - inv_cell_width: inverse of the width of each cell (sized to max smoothing length)
    """
    if len(gas_pos) == 0:  # you can't hit this in principle, but I'm leaving it here in case the code changes in future
        empty = np.empty(0, dtype=np.int64)
        offsets = np.zeros(1, dtype=np.int64)
        return empty, offsets, 0, 0, 0.0, 0.0, 0.0  # match type check

    # set the maximum cell width to h_max so a star will always access all gas which contributes to its attenutation
    inv_cell_width = 1 / np.max(
        smoothing_lengths
    )  # optimisation: compute inverse here then use faster multiplication instruction

    # np.min/max with axis arg is not supported in numba (yet)
    origin_x = np.min(gas_pos[:, ax0])
    origin_y = np.min(gas_pos[:, ax1])
    max_x = np.max(gas_pos[:, ax0])
    max_y = np.max(gas_pos[:, ax1])
    n_cells_x = int((max_x - origin_x) * inv_cell_width) + 1  # padding so particles at the edge are always included
    n_cells_y = int((max_y - origin_y) * inv_cell_width) + 1
    
    n_particles = len(gas_pos)
    cell_ids = np.empty(
        shape=n_particles, dtype=np.int32
    )  # NOTE: int32 should suffice here since this is performance-critical

    for i in range(n_particles):
        ix = int((gas_pos[i, ax0] - origin_x) * inv_cell_width)
        iy = int((gas_pos[i, ax1] - origin_y) * inv_cell_width)
        cell_idx = ix * n_cells_y + iy  # row-major ordering
        cell_ids[i] = cell_idx

    sort_order = np.argsort(cell_ids, kind="quicksort")  # NOTE: dense, not sparse, due to the geometry of the cells
    n_total_cells = n_cells_x * n_cells_y
    cell_offsets = np.zeros(n_total_cells + 1, dtype=np.int64)

    # add number of particles in each cell (offsets becomes the number of particles in cell i-1)
    for i in range(n_particles):
        cell_offsets[cell_ids[i] + 1] += 1

    # then add per-cell counts to the next offset so offsets becomes actually particle-indexable
    for i in range(n_total_cells):
        cell_offsets[i + 1] += cell_offsets[i]

    return sort_order, cell_offsets, n_cells_x, n_cells_y, origin_x, origin_y, inv_cell_width

def test_rotated_gas_star_positions(
    # namedtuple data containers
    star_data: StarData,
    gas_data: GasData,
    phot_constants: PhotometryConstants,
    gal_com_pos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, int, float, float, float]:
    """
    the rotation matrix application from compute_photometric_properties or smth
    
    gas_pos, star_pos, n_cells_x, n_cells_y, origin_x, origin_y, inv_cell_width
    """

    # index mapping
    gas_start = gas_data.offsets[0]
    gas_end = gas_data.offsets[0 + 1]
    gas_slice = gas_data.idx_sorted[gas_start:gas_end]

    star_start = star_data.offsets[0]
    star_end = star_data.offsets[0 + 1]
    star_slice = star_data.idx_sorted[star_start:star_end]
    
    rot = phot_constants.rotation_matrices[0]
    star_pos = star_data.pos[star_slice] @ rot.T
    com_pos = gal_com_pos[0] @ rot.T
    gas_pos = gas_data.pos[gas_slice] @ rot.T
    
    gas_pos -= com_pos
    star_pos -= com_pos
    
    los_axis = phot_constants.los_axis
    ax0 = (los_axis + 1) % 3
    ax1 = (los_axis + 2) % 3
    
    _, cell_offsets, n_cells_x, n_cells_y, origin_x, origin_y, inv_cell_width = build_grid(
        gas_pos=gas_pos,
        smoothing_lengths=gas_data.smoothing_lengths[gas_slice],
        ax0=ax0,
        ax1=ax1,
    )
    
    for i in range(n_cells_x * n_cells_y):
        start = cell_offsets[i]
        end = cell_offsets[i + 1]
        print(end - start)
    
    return gas_pos, star_pos, n_cells_x, n_cells_y, origin_x, origin_y, inv_cell_width


@njit(cache=True)
def compute_ifu_metal_column_densities(
    # particle data
    star_pos: np.ndarray,
    gas_pos: np.ndarray,
    gas_mass: np.ndarray,
    gas_metallicity: np.ndarray,
    smoothing_lengths: np.ndarray,
    # grid data
    sort_order: np.ndarray,
    cell_offsets: np.ndarray,
    n_cells: tuple[int, int], # (x, y)
    origin: tuple[float, float], # (x, y)
    inv_cell_width: float,    
    # misc
    neighbour_offsets: np.ndarray,
    kernel_table: np.ndarray,
    axes: tuple[int, int, int], # (los, ax0, ax1)
) -> np.ndarray:
    """
    Computes the total metal column density from gas along the LOS for the stars in a galaxy along
    the LOS. Returns:

    - Z_col: the total metal column density from gas along the LOS
    This is identical to the standard photometry method `compute_metal_column_densities`, expect this
    uses a precomputed gas cell grid. Output-pixel mapping is independent of this search grid.
    """
    los_axis, ax0, ax1 = axes
    n_cells_x, n_cells_y = n_cells
    origin_x, origin_y = origin

    n_bins = len(kernel_table) - 1
    n_stars = len(star_pos)
    Z_col = np.zeros(shape=n_stars, dtype=np.float64)
    
    # precomputed arrays + micro-optimisations for indexing in the nested loop
    inv_h = 1.0 / smoothing_lengths  # likewise for smoothing lengths
    h_sq = smoothing_lengths**2
    gas_weights = (gas_mass * gas_metallicity) / h_sq

    for i in range(n_stars):  # outer loop over stars
        cx = int((star_pos[i, ax0] - origin_x) * inv_cell_width)
        cy = int((star_pos[i, ax1] - origin_y) * inv_cell_width)
        cx = min(
            max(cx, 0), (n_cells_x - 1)
        )  # clip because cells were built on gas so stars can be outside the covered region
        cy = min(max(cy, 0), (n_cells_y - 1))
        for j in range(len(neighbour_offsets)):  # loop over cells (cells are 2D so we only check 9 adjacent cells)
            nx = cx + neighbour_offsets[j, 0]
            ny = cy + neighbour_offsets[j, 1]

            if nx < 0 or nx >= n_cells_x or ny < 0 or ny >= n_cells_y:
                continue  # don't need to check neighbouring cells if we are at the edge

            cell_id = nx * n_cells_y + ny  # row major ordering again
            start = cell_offsets[cell_id]  # slice into the sort_order array to get the gas particles in the cell
            end = cell_offsets[cell_id + 1]

            for idx in range(start, end):  # inner loop over gas in each cell
                g = sort_order[idx]  # gas index

                # observer lives at -infinity
                dx_los = gas_pos[g, los_axis] - star_pos[i, los_axis]
                if dx_los > 0:
                    # gas behind the star does not have any effect. TODO: what if the gas is less than 1 smoothing length behind?
                    continue

                dx_ax0 = gas_pos[g, ax0] - star_pos[i, ax0]
                dx_ax1 = gas_pos[g, ax1] - star_pos[i, ax1]
                b_sq = dx_ax0**2 + dx_ax1**2

                if b_sq >= h_sq[g]:
                    continue  # gas particles beyond 1 smoothing length away have 0 weight

                b_over_h = np.sqrt(b_sq) * inv_h[g]  # kernel table is keyed by b/h
                table_idx = int(n_bins * b_over_h)
                kernel_weight = kernel_table[table_idx]

                # metal mass with kernel weight normalised to surface element
                Z_col[i] += gas_weights[g] * kernel_weight

    return Z_col
