/*
 * Display MolViewSpec states in interactive Mol* canvases.
 *
 * Each '<div class="molview" data-mvs="NAME">' element is filled with a canvas
 * showing the state from the script 'NAME.js' in the '_static/molview/' directory.
 * The static image in the element is shown, until the canvas is ready, and stays
 * if the canvas cannot be created.
 * As the Mol* bundle is large, it is only loaded on pages that contain such an
 * element.
 */
(function () {
    "use strict";

    // The '_static' directory, if this script is loaded from a file
    const STATIC_URL = document.currentScript && document.currentScript.src
        ? new URL(".", document.currentScript.src)
        : null;
    // No UI elements: The canvas is only controlled via the mouse
    const VIEWER_OPTIONS = {
        layoutIsExpanded: false,
        layoutShowControls: false,
        layoutShowRemoteState: false,
        layoutShowSequence: false,
        layoutShowLog: false,
        layoutShowLeftPanel: false,
        viewportShowReset: false,
        viewportShowScreenshotControls: false,
        viewportShowControls: false,
        viewportShowExpand: false,
        viewportShowToggleFullscreen: false,
        viewportShowSettings: false,
        viewportShowSelectionMode: false,
        viewportShowAnimation: false,
        viewportShowTrajectoryControls: false,
        viewportFocusBehavior: "disabled",
        volumeStreamingDisabled: true,
    };

    let molstarPromise = null;
    // Maps the name of each requested state to the callback that receives it
    const callbacks = new Map();
    // Maps the name of each requested state to the promise of its MVSJ string
    const states = new Map();

    /* Load the Mol* bundle, unless this already happened. */
    function loadMolstar() {
        if (window.molstar) {
            return Promise.resolve(window.molstar);
        }
        if (molstarPromise === null) {
            molstarPromise = new Promise((resolve, reject) => {
                const style = document.createElement("link");
                style.rel = "stylesheet";
                style.href = new URL("molstar/molstar.css", STATIC_URL);
                document.head.appendChild(style);
                const script = document.createElement("script");
                script.src = new URL("molstar/molstar.js", STATIC_URL);
                script.onload = () => resolve(window.molstar);
                script.onerror = () => reject(new Error("Cannot load Mol*"));
                document.head.appendChild(script);
            });
        }
        return molstarPromise;
    }

    /* Wait until the camera is in place and the scene is drawn. */
    function nextFrames() {
        return new Promise((resolve) => {
            requestAnimationFrame(() => requestAnimationFrame(resolve));
        });
    }

    /*
     * Move the camera along its viewing direction, so that the displayed atoms fill
     * the canvas, as the default camera position of Mol* leaves a wide margin.
     */
    function fitCamera(plugin) {
        // The space left between the atom centers and the border of the canvas
        const MARGIN = 2.0;
        const canvas3d = plugin.canvas3d;
        const { position, target, up, fov } = canvas3d.camera.getSnapshot();
        const cross = (a, b) => [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        const normalize = (a) => {
            const length = Math.sqrt(dot(a, a));
            return [a[0] / length, a[1] / length, a[2] / length];
        };
        // The axes of the camera coordinate system
        const forward = normalize([
            target[0] - position[0],
            target[1] - position[1],
            target[2] - position[2],
        ]);
        const right = normalize(cross(forward, up));
        const top = cross(right, forward);

        // The atom coordinates in the camera coordinate system
        const coord = [];
        for (const structure of plugin.managers.structure.hierarchy.current.structures) {
            for (const component of structure.components) {
                for (const unit of component.cell.obj?.data.units ?? []) {
                    const conformation = unit.conformation;
                    for (let i = 0; i < unit.elements.length; i++) {
                        const element = unit.elements[i];
                        const atom = [
                            conformation.x(element),
                            conformation.y(element),
                            conformation.z(element),
                        ];
                        coord.push([dot(atom, right), dot(atom, top), dot(atom, forward)]);
                    }
                }
            }
        }
        if (coord.length === 0) {
            return;
        }
        // Center the atoms in the image plane
        const center = [0, 1].map((dim) => {
            let min = Infinity;
            let max = -Infinity;
            for (const c of coord) {
                min = Math.min(min, c[dim]);
                max = Math.max(max, c[dim]);
            }
            return (min + max) / 2;
        });
        // Find the position on the viewing axis, from which all atoms are visible
        const { drawingBufferWidth, drawingBufferHeight } = canvas3d.webgl.gl;
        const tanY = Math.tan(fov / 2);
        const tanX = tanY * drawingBufferWidth / drawingBufferHeight;
        let depth = Infinity;
        for (const [x, y, z] of coord) {
            depth = Math.min(
                depth,
                z - (Math.abs(x - center[0]) + MARGIN) / tanX,
                z - (Math.abs(y - center[1]) + MARGIN) / tanY,
            );
        }
        const toWorld = (c) => [0, 1, 2].map(
            (dim) => c[0] * right[dim] + c[1] * top[dim] + c[2] * forward[dim]
        );
        canvas3d.camera.setState({
            position: toWorld([center[0], center[1], depth]),
            target: toWorld([center[0], center[1], dot(target, forward)]),
        }, 0);
    }

    /* Describe the atom at the given location in a single row. */
    function atomLabel(location, withAtom) {
        const { StructureProperties } = window.molstar.lib.structure;
        const parts = [
            location.unit.model.entry,
            StructureProperties.chain.auth_asym_id(location),
            StructureProperties.atom.auth_comp_id(location) + " " +
                StructureProperties.residue.auth_seq_id(location) +
                StructureProperties.residue.pdbx_PDB_ins_code(location),
        ];
        if (withAtom) {
            parts.push(StructureProperties.atom.auth_atom_id(location));
        }
        return parts.filter((part) => part).join(" | ");
    }

    /*
     * Replace the default labels shown when hovering over atoms or bonds
     * by a more concise variant that fits into a single row.
     */
    function setLabelProvider(plugin) {
        const { StructureElement, StructureProperties, Bond } =
            window.molstar.lib.structure;
        const labels = plugin.managers.lociLabels;
        labels.providers
            .filter((provider) => provider.priority === 100)
            .forEach((provider) => labels.removeProvider(provider));
        labels.addProvider({
            label: (loci) => {
                if (StructureElement.Loci.is(loci)) {
                    const location = StructureElement.Loci.getFirstLocation(
                        loci
                    );
                    if (location === undefined) return undefined;
                    return atomLabel(
                        location, StructureElement.Loci.size(loci) === 1
                    );
                }
                if (Bond.isLoci(loci) && loci.bonds.length > 0) {
                    const bond = loci.bonds[0];
                    const [a, b] = [
                        [bond.aUnit, bond.aIndex], [bond.bUnit, bond.bIndex],
                    ].map(([unit, index]) => StructureElement.Location.create(
                        loci.structure, unit, unit.elements[index]
                    ));
                    // Do not repeat the residue, if both atoms are part of it
                    return atomLabel(a, false) === atomLabel(b, false)
                        ? atomLabel(a, true) + " \u2014 " +
                            StructureProperties.atom.auth_atom_id(b)
                        : atomLabel(a, true) + " \u2014 " + atomLabel(b, true);
                }
                return undefined;
            },
            priority: 100,
        });
    }

    /* Show the given MVSJ string in the given element. */
    async function show(element, mvsj, fit) {
        const molstar = await loadMolstar();
        const config = molstar.lib.plugin.PluginConfig;
        const viewer = await molstar.Viewer.create(element, {
            ...VIEWER_OPTIONS,
            config: [
                [config.Viewport.ShowIllumination, false],
                [config.Viewport.ShowXR, "never"],
            ],
        });
        const plugin = viewer.plugin;
        // Hide the coordinate system axes in the corner of the canvas
        plugin.canvas3d.setProps({
            camera: { helper: { axes: { name: "off", params: {} } } },
        });
        // Highlight and label single atoms instead of entire residues
        plugin.managers.interactivity.setProps({ granularity: "element" });
        setLabelProvider(plugin);
        // The sanity checks would complain about the embedded structure
        await viewer.loadMvsData(mvsj, "mvsj", { sanityChecks: false });
        await nextFrames();
        if (fit) {
            fitCamera(plugin);
        }
        // Avoid that atoms between the camera and a focused part of the
        // structure are clipped
        const camera = plugin.canvas3d.camera;
        camera.setState({ radius: camera.state.radiusMax }, 0);

        const snapshots = plugin.managers.snapshot;
        if (snapshots.state.entries.size > 1) {
            // Play the snapshots as animation:
            // The camera is only set by the first snapshot (which is already
            // loaded), to avoid that the animation overrides the user input
            snapshots.state.entries.forEach((entry) => {
                entry.snapshot.camera = undefined;
            });
            snapshots.play();
        }
        return viewer;
    }

    /* Render the given MVSJ string into a PNG image, returned as data URL. */
    async function render(mvsj, fit, width, height) {
        // As this function only runs when the documentation is built,
        // this lets the build fail for states that violate the MolViewSpec
        const issues = molstar.PluginExtensions.mvs.MVSData.validationIssues(
            JSON.parse(mvsj), { noExtra: true }
        );
        if (issues) {
            throw new Error(
                "Invalid MolViewSpec state:\n" + issues.join("\n")
            );
        }
        const element = document.createElement("div");
        element.style.position = "relative";
        element.style.width = `${width}px`;
        element.style.height = `${height}px`;
        document.body.appendChild(element);
        const viewer = await show(element, mvsj, fit);
        try {
            await viewer.plugin.managers.snapshot.stop();
            await nextFrames();
            const screenshot = viewer.plugin.helpers.viewportScreenshot;
            screenshot.behaviors.values.next({
                ...screenshot.values,
                resolution: { name: "custom", params: { width, height } },
                transparent: false,
                axes: { name: "off", params: {} },
            });
            return await screenshot.getImageDataUri();
        } finally {
            viewer.dispose();
            element.remove();
        }
    }

    /* Called by the script loaded in `loadState()` to hand over the state. */
    function register(name, mvsj) {
        callbacks.get(name)?.(mvsj);
    }

    /*
     * Load the MVSJ string with the given name from the '_static' directory.
     * Elements showing the same view share the request.
     */
    function loadState(name) {
        if (!states.has(name)) {
            states.set(name, new Promise((resolve, reject) => {
                callbacks.set(name, resolve);
                const script = document.createElement("script");
                script.src = new URL(`molview/${name}.js`, STATIC_URL);
                script.onerror = () => {
                    // Allow another attempt
                    states.delete(name);
                    reject(new Error(`Cannot load view '${name}'`));
                };
                document.head.appendChild(script);
            }));
        }
        return states.get(name);
    }

    /* Fill an element with the canvas, as soon as it is scrolled into view. */
    function showLazily(element) {
        const observer = new IntersectionObserver((entries) => {
            if (!entries.some((entry) => entry.isIntersecting)) {
                return;
            }
            observer.disconnect();
            // The canvas is created below the static image of the view
            const canvas = document.createElement("div");
            element.prepend(canvas);
            loadState(element.dataset.mvs)
                .then((mvsj) => show(canvas, mvsj, element.dataset.fit === "true"))
                .then(() => element.querySelector(":scope > img")?.remove())
                .catch((error) => {
                    // The static image stays
                    canvas.remove();
                    console.error(error);
                });
        }, { rootMargin: "200px" });
        observer.observe(element);
    }

    window.biotiteMolView = { show, render, register };
    document.addEventListener("DOMContentLoaded", () => {
        document.querySelectorAll("div.molview[data-mvs]").forEach(showLazily);
    });
})();
