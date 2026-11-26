

# default libraries
from dataclasses import dataclass

# other packages
import numpy as np

# internal imports
from ..utils.dynamic_analyser import StageResult
from .datacube import Axis
from ..log import get_logger

logger = get_logger()


@dataclass(frozen=True)
class IFUCube(StageResult): # NOTE: not sure this is the best idea, but would allow internals integration
    axes: tuple[Axis, Axis, Axis]

    def create_ifu_cube_view(self):
        logger.info("Building IFU cube view")
        
        import matplotlib.pyplot as plt
        from matplotlib.pyplot import Slider
        
        wavelengths = self["wavelengths"]
        spectra = self["spectra"]
        
        cube = np.asarray(spectra)
        if cube.ndim == 4 and cube.shape[0] == 1:
            cube = cube[0]
        if cube.ndim != 3:
            raise ValueError(
                "Expected spectra with shape (pixel_x, pixel_y, wavelength); "
                f"got {cube.shape}."
            )

        wavelengths = np.asarray(wavelengths)
        if wavelengths.ndim != 1 or len(wavelengths) != cube.shape[2]:
            raise ValueError(
                "Expected one wavelength value for each spectral channel; "
                f"got {wavelengths.shape} for cube shape {cube.shape}."
            )
        if (
            not np.all(np.isfinite(wavelengths))
            or np.any(wavelengths <= 0)
            or np.any(np.diff(wavelengths) <= 0)
        ):
            raise ValueError("Wavelengths must be finite, positive, and increasing.")
        if not cube.shape[0] or not cube.shape[1] or not cube.shape[2]:
            raise ValueError("The IFU cube must not have empty axes.")

        finite_cube = np.where(np.isfinite(cube), cube, 0)
        integrated_spectrum = np.sum(finite_cube, axis=(0, 1))
        initial_channel = cube.shape[2] // 2
        pixel_x, pixel_y = cube.shape[0] // 2, cube.shape[1] // 2

        fig, (image_ax, spectrum_ax) = plt.subplots(1, 2, figsize=(12, 5))
        fig.subplots_adjust(bottom=0.22, wspace=0.32)

        def channel_image(channel: int) -> np.ndarray:
            return np.ma.masked_invalid(cube[:, :, channel].T)

        image = image_ax.imshow(
            channel_image(initial_channel),
            origin="lower",
            interpolation="nearest",
            cmap="magma",
        )
        image_ax.set(
            xlabel="Pixel x index",
            ylabel="Pixel y index",
            title=f"Channel {initial_channel}: {wavelengths[initial_channel]:g} Angstrom",
        )
        colorbar = fig.colorbar(image, ax=image_ax)
        colorbar.set_label("Flux (limits autoscaled for each wavelength)")

        pixel_marker, = image_ax.plot(
            [],
            [],
            marker="+",
            color="cyan",
            markersize=12,
            markeredgewidth=2,
            linestyle="none",
        )
        spectrum_values = integrated_spectrum

        def positive_spectrum(values: np.ndarray) -> np.ma.MaskedArray:
            return np.ma.masked_where(~np.isfinite(values) | (values <= 0), values)

        spectrum_line, = spectrum_ax.plot(
            wavelengths,
            positive_spectrum(spectrum_values),
            color="tab:blue",
        )
        spectrum_ax.set(
            xlabel="Wavelength (Angstrom)",
            ylabel="Spectral flux (model units, log scale)",
            title="Integrated spectrum (sum over spatial pixels)",
        )
        spectrum_ax.set_xscale("log")
        spectrum_ax.set_yscale("log")
        spectrum_ax.grid(True, alpha=0.3)
        wavelength_marker = spectrum_ax.axvline(
            wavelengths[initial_channel],
            color="tab:red",
            linestyle="--",
            label="Displayed wavelength",
        )
        flux_marker, = spectrum_ax.plot(
            [],
            [],
            marker="o",
            color="red",
            markersize=6,
            linestyle="none",
            label="Flux at displayed wavelength",
        )
        flux_text = spectrum_ax.text(
            0.02,
            0.98,
            "",
            transform=spectrum_ax.transAxes,
            va="top",
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
        )
        spectrum_ax.legend()

        def update_spectral_marker(channel: int) -> None:
            value = spectrum_values[channel]
            if np.isfinite(value) and value > 0:
                flux_marker.set_data([wavelengths[channel]], [value])
                flux_text.set_text(f"Flux at displayed wavelength: {value:.3e}")
            else:
                flux_marker.set_data([], [])
                flux_text.set_text("Flux at displayed wavelength: zero or invalid")

        update_spectral_marker(initial_channel)

        def update_channel(value: float) -> None:
            channel = round(value)
            plane = cube[:, :, channel].T
            image.set_data(np.ma.masked_invalid(plane))

            finite_values = plane[np.isfinite(plane)]
            if finite_values.size:
                low, high = np.percentile(finite_values, [1, 99])
                if low == high:
                    high = low + max(abs(low) * 0.01, 1e-12)
                image.set_clim(low, high)
            else:
                image.set_clim(0, 1)

            image_ax.set_title(
                f"Channel {channel}: {wavelengths[channel]:g} Angstrom"
            )
            wavelength_marker.set_xdata(
                [wavelengths[channel], wavelengths[channel]]
            )
            update_spectral_marker(channel)
            fig.canvas.draw_idle()

        def select_pixel(event) -> None:
            nonlocal pixel_x, pixel_y, spectrum_values
            if event.inaxes is not image_ax or event.xdata is None or event.ydata is None:
                return

            selected_x = round(event.xdata)
            selected_y = round(event.ydata)
            if not (0 <= selected_x < cube.shape[0] and 0 <= selected_y < cube.shape[1]):
                return

            pixel_x, pixel_y = selected_x, selected_y
            spectrum_values = cube[pixel_x, pixel_y, :]
            pixel_marker.set_data([pixel_x], [pixel_y])
            pixel_marker.set_visible(True)
            spectrum_line.set_ydata(positive_spectrum(spectrum_values))
            spectrum_ax.set_title(f"Pixel ({pixel_x}, {pixel_y})")
            if np.any(np.isfinite(spectrum_values) & (spectrum_values > 0)):
                spectrum_ax.relim()
                spectrum_ax.autoscale_view(scalex=False)
            update_spectral_marker(round(wavelength_slider.val))
            fig.canvas.draw_idle()

        fig.canvas.mpl_connect("button_press_event", select_pixel)

        slider_ax = fig.add_axes((0.18, 0.08, 0.64, 0.04))
        wavelength_slider = Slider(
            slider_ax,
            "Spectral channel",
            0,
            cube.shape[2] - 1,
            valinit=initial_channel,
            valstep=1,
        )
        wavelength_slider.on_changed(update_channel)

        fig.suptitle(
            "Integrated spectrum shown initially; click a pixel to view its spectrum"
        )
        
        plt.show()
        # return fig, wavelength_slider
