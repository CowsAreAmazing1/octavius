

# default libraries
from dataclasses import dataclass
from itertools import cycle

# other packages
import numpy as np

# internal imports
from ..utils.dynamic_analyser import StageResult
from .datacube import Axis, add_axis
from ..log import get_logger

logger = get_logger()


@dataclass(frozen=True)
class IFUCube(StageResult): # NOTE: not sure this is the best idea, but would allow internals integration
    axes: tuple[Axis, Axis, Axis]

    def render_mpl(self):
        """Display an interactive spatial and spectral view of the IFU cube.

        The left panel shows the selected wavelength channel. Use the channel
        slider to change wavelengths, or click a spatial pixel to show its
        spectrum in the right panel. The integrated spectrum is shown initially.

        This method builds and plt.show()s a pyplot window.
        """
        logger.info("Building IFU cube view")
        
        import matplotlib.pyplot as plt
        from matplotlib.pyplot import Slider
        
        wavelengths = self["wavelengths"]
        spectra = self["spectra"]
        
        
        cube = np.asarray(spectra)
        print(cube.shape)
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

        channel_clims = np.empty((cube.shape[2], 2), dtype=np.float64)
        for channel in range(cube.shape[2]):
            plane = cube[:, :, channel]
            finite_values = plane[np.isfinite(plane)]
            if finite_values.size:
                low, high = np.percentile(finite_values, [1, 99])
                if low == high:
                    high = low + max(abs(low) * 0.01, 1e-12)
                channel_clims[channel] = (low, high)
            else:
                channel_clims[channel] = (0.0, 1.0)

        fig, (image_ax, colorbar_ax, spectrum_ax) = plt.subplots(
            1,
            3,
            figsize=(16, 9),
            gridspec_kw={"width_ratios": [5, 0.1, 1.5]},
        )
        fig.subplots_adjust(left=0.05, right=0.99, top=0.95, bottom=0.12, wspace=0.25)

        def channel_image(channel: int) -> np.ndarray:
            return np.ma.masked_invalid(cube[:, :, channel].T)

        image = image_ax.imshow(
            channel_image(initial_channel),
            origin="lower",
            interpolation="nearest",
            cmap="magma",
            vmin=channel_clims[initial_channel, 0],
            vmax=channel_clims[initial_channel, 1],
        )
        image_ax.set(
            xlabel="Pixel x index",
            ylabel="Pixel y index",
            title=f"Channel {initial_channel}: {wavelengths[initial_channel]:g} Angstrom",
        )
        colorbar = fig.colorbar(image, cax=colorbar_ax)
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
            image.set_clim(channel_clims[channel, 0], channel_clims[channel, 1])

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

        slider_ax = fig.add_axes((0.13, 0.045, 0.76, 0.035))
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

        manager = plt.get_current_fig_manager()
        window = getattr(manager, "window", None)
        if window is not None and hasattr(window, "showMaximized"):
            window.showMaximized()
        
        plt.show()
        # return fig, wavelength_slider

    def render_vispy(
        self, 
        colormap: str | None = None,
        x_scale: float = 2.0,
        vmin: float | None = None,
        vmax: float | None = None,
    ):
        """Create an interactive Vispy volume view of the IFU cube.

        Wavelength is mapped to the X axis using uniformly spaced log-wavelength
        samples; the two spatial axes occupy Y and Z. By default, the wavelength
        extent matches the larger spatial dimension. ``x_scale`` scales that
        extent without changing the spatial dimensions.

        Starts the Vispy event loop. Keyboard controls: 1 cycles render methods,
        2 switches cameras, and 3 cycles intensity normalizations.
        """
        logger.info("Building Vispy IFU cube view")

        from vispy import app, scene
        from vispy.color import Colormap
        from vispy.visuals.transforms import STTransform
        
        if not colormap:
            from .datacube import _default_cmap
            cmap = Colormap(_default_cmap()(np.linspace(0.0, 1.0, 1024)))

        if not isinstance(x_scale, (int, float, np.integer, np.floating)) or not np.isfinite(x_scale) or x_scale <= 0:
            raise ValueError("x_scale must be a finite positive number.")

        cube = np.asarray(self["spectra"], dtype=np.float32)
        if cube.ndim == 4 and cube.shape[0] == 1:
            cube = cube[0]
        if cube.ndim != 3 or any(size == 0 for size in cube.shape):
            raise ValueError(
                "Expected a non-empty (pixel_x, pixel_y, wavelength) cube; "
                f"got shape {cube.shape}."
            )
        if not np.all(np.isfinite(cube)):
            raise ValueError("The IFU cube contains non-finite intensity values.")
        if np.any(cube < 0):
            raise ValueError("The IFU cube contains negative intensity values.")

        wavelengths = np.asarray(self["wavelengths"], dtype=np.float64)
        if wavelengths.ndim != 1 or len(wavelengths) != cube.shape[2]:
            raise ValueError(
                "Expected one wavelength value for every spectral channel; "
                f"got {wavelengths.shape} for cube shape {cube.shape}."
            )
        if not np.all(np.isfinite(wavelengths)) or np.any(wavelengths <= 0):
            raise ValueError("Wavelengths must be finite and positive.")

        log_wavelengths = np.log10(wavelengths)
        if np.any(np.diff(log_wavelengths) <= 0):
            raise ValueError("Wavelengths must be strictly increasing.")

        uniform_log_wavelengths = np.linspace(
            log_wavelengths[0], log_wavelengths[-1], len(log_wavelengths)
        )
        if not np.allclose(
            np.diff(log_wavelengths),
            np.diff(uniform_log_wavelengths),
            rtol=1e-5,
            atol=0,
        ):
            flat_cube = cube.reshape(-1, cube.shape[2])
            resampled = np.empty(flat_cube.shape, dtype=np.float32)
            for pixel_index, spectrum in enumerate(flat_cube):
                resampled[pixel_index] = np.interp(
                    uniform_log_wavelengths, log_wavelengths, spectrum
                )
            cube = resampled.reshape(cube.shape)

        intensity_min = float(cube.min() if vmin is None else vmin)
        intensity_max = float(cube.max() if vmax is None else vmax)
        positive_intensities = cube[cube > 0]
        log_floor = float(positive_intensities.min() if vmin is None else vmin)

        if intensity_min == intensity_max:
            normalized_linear = np.ones_like(cube)
        else:
            normalized_linear = (cube - intensity_min) / (intensity_max - intensity_min)

        if log_floor == intensity_max:
            normalized_log = (cube > 0).astype(np.float32)
            normalized_loglog = normalized_log.copy()
        else:
            log_floor_value = np.log10(log_floor)
            log_max_value = np.log10(intensity_max)
            log_data = np.log10(np.maximum(cube, log_floor))
            normalized_log = (log_data - log_floor_value) / (
                log_max_value - log_floor_value
            )

            loglog_data = np.log1p(
                np.log(np.maximum(cube, log_floor) / log_floor)
            )
            loglog_max = np.log1p(np.log(intensity_max / log_floor))
            normalized_loglog = loglog_data / loglog_max

        # Vispy volume arrays are ordered (Z, Y, X); put wavelength along X.
        linear_data = normalized_linear.transpose(1, 0, 2).astype(np.float32)
        log_data = normalized_log.transpose(1, 0, 2).astype(np.float32)
        loglog_data = normalized_loglog.transpose(1, 0, 2).astype(np.float32)
        nx, ny, n_wavelengths = cube.shape
        spatial_extent = float(max(nx, ny))
        wavelength_scale = spatial_extent * float(x_scale) / n_wavelengths

        canvas = scene.SceneCanvas(
            keys="interactive",
            size=(1000, 900),
            title=(
                "IFU volume: X=log10(wavelength/Angstrom), "
                "Y=pixel x, Z=pixel y, "
                f"{wavelengths[0]:.1f}-{wavelengths[-1]:.1f} Angstrom"
            ),
            show=True,
            bgcolor="black",
        )
        canvas.measure_fps()
        view = canvas.central_widget.add_view()
        linear_volume = scene.visuals.Volume(
            linear_data,
            parent=view.scene,
            method="mip",
            cmap=cmap,
            clim=(0.0, 1.0),
        )
        log_volume = scene.visuals.Volume(
            log_data,
            parent=view.scene,
            method="mip",
            cmap=cmap,
            clim=(0.0, 1.0),
        )
        loglog_volume = scene.visuals.Volume(
            loglog_data,
            parent=view.scene,
            method="mip",
            cmap=cmap,
            clim=(0.0, 1.0),
        )
        for volume in (linear_volume, log_volume, loglog_volume):
            volume.transform = STTransform(scale=(wavelength_scale, 1.0, 1.0))
        linear_volume.visible = False
        log_volume.visible = True
        loglog_volume.visible = False
        normalization = "logarithmic"

        center = np.array(
            [n_wavelengths * wavelength_scale / 2, nx / 2, ny / 2]
        )
        # add_axis(view.scene, center=center, length=min(nx, ny) * 0.25)
        cam1 = scene.cameras.TurntableCamera(
            parent=view.scene,
            center=center,
            fov=60,
            name="Turntable",
        )
        cam2 = scene.cameras.ArcballCamera(
            parent=view.scene,
            center=center,
            fov=60,
            name="Arcball",
        )
        view.camera = cam1

        methods = cycle(
            ["mip", "attenuated_mip", "translucent", "additive", "average", "iso"]
        )
        cameras = cycle([cam2, cam1])

        @canvas.events.key_press.connect
        def on_key_press(event):
            nonlocal normalization
            if event.text == "1":
                method = next(methods)
                for volume in (linear_volume, log_volume, loglog_volume):
                    volume.method = method
                print(f"Render method: {method}")
            elif event.text == "2":
                view.camera = next(cameras)
                print(view.camera.name + " camera")
            elif event.text == "3":
                normalization = {
                    "linear": "logarithmic",
                    "logarithmic": "loglog",
                    "loglog": "linear",
                }[normalization]
                linear_volume.visible = normalization == "linear"
                log_volume.visible = normalization == "logarithmic"
                loglog_volume.visible = normalization == "loglog"
                print(f"{normalization.capitalize()} normalization")

        logger.info(
            "Created IFU volumes with shape (Z, Y, X) %s and intensity range "
            "%.3e to %.3e.",
            linear_data.shape,
            intensity_min,
            intensity_max,
        )
        app.run()
        
