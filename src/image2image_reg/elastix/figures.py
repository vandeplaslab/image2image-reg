from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from loguru import logger
from natsort import natsorted


def read_elastix_iteration_data(iteration_txt: Path | str) -> dict[str, np.ndarray]:
    """
    Read and parse elastix iteration info.

    Parameters
    ----------
    iteration_txt: str or Path
        File path to an elastix iteration info file.

    Returns
    -------
    iteration_dict: Dict[str, np.ndarray]
        dict containing keys of the data in the information: iteration, metric, time, etc.
    """
    with open(iteration_txt) as f:
        iteration_data = f.readlines()

    iteration_data = [it.split("\t") for it in iteration_data[1:]]

    return {
        "iteration": np.array([int(it[0]) for it in iteration_data]),
        "metric": np.array([float(it[1]) for it in iteration_data]),
        "time[a]": np.array([float(it[2]) for it in iteration_data]),
        "step_size": np.array([float(it[3]) for it in iteration_data]),
        "gradient": np.array([float(it[4]) for it in iteration_data]),
        "iter_time": np.array([float(it[5]) for it in iteration_data]),
    }


def read_elastix_iteration_dir(registration_dir: Path | str) -> dict[int, dict[int, dict[str, np.ndarray]]]:
    """
    Read a directory of iteration info and save organize it in a dict for access and plotting.

    Parameters
    ----------
    registration_dir: str or Path
        output directory of the elastix registration data

    Returns
    -------
    all_iteration_data: Dict[int, Dict[int, Dict[str, np.ndarray]]]
        Data for each registration. Keys are 0, 1, 2 for first transform, second transform, etc.
        sub-keys of each top level key are resolution 0, 1, 2, etc.

    """
    iter_info_fps = sorted(Path(registration_dir).glob("IterationInfo*"))
    iter_info_fps = [Path(fp) for fp in natsorted([str(fp) for fp in iter_info_fps])]

    all_iteration_data = {}
    for iter_fp in iter_info_fps:
        model_idx = int(iter_fp.name.split(".")[1])
        if model_idx not in all_iteration_data:
            all_iteration_data.update({model_idx: {}})
        res_idx = int(iter_fp.name.split(".")[2].strip("R"))
        model_res_data = read_elastix_iteration_data(iter_fp)
        all_iteration_data[model_idx].update({res_idx: model_res_data})

    return all_iteration_data


def read_elastix_intermediate_transform_data(transform_txt: Path | str) -> dict[str, str]:
    """
    Read transformation data into a dict for each intermediate transform.

    Parameters
    ----------
    transform_txt: str or Path
        file path to the transform parameters file.

    Returns
    -------
    elastix_transform_data: Dict[str,str]
        Transform parameters for each transform in the sequence

    """
    elastix_transform_data = {}
    try:
        with open(transform_txt) as f:
            transform_parameters = f.readlines()

        for param in transform_parameters:
            if param[0] == "/":
                continue
            if param[0] == "\n":
                continue
            param = param.replace("(", "").replace(")", "").replace("\n", "").replace('"', "")
            param_name, param_vals = param.split(" ", 1)
            elastix_transform_data.update({param_name: param_vals})
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Could not fully parse elastix transform file '{transform_txt}': {exc}")
    return elastix_transform_data


def read_elastix_transform_dir(registration_dir: Path | str) -> dict[int, dict[int, dict[str, str]]]:
    """
    Read an elastix output directory's transformation data.

    Parameters
    ----------
    registration_dir: str or Path
        file path to the elastix output directory

    Returns
    -------
    all_tform_data: Dict[int, Dict[int, Dict[str, str]]]
        Transform paramteter data for each registration. Keys are 0, 1, 2 for first transform, second transform, etc.
        sub-keys of each top level key are resolution 0, 1, 2, etc.

    """
    tform_info_fps = sorted(Path(registration_dir).glob("TransformParameters*"))
    tform_info_fps = [Path(fp) for fp in natsorted([str(fp) for fp in tform_info_fps])]

    all_tform_data = {}
    for tform_fp in tform_info_fps:
        if len(tform_fp.name.split(".")) > 3:
            model_idx = int(tform_fp.name.split(".")[1])
            if model_idx not in all_tform_data:
                all_tform_data.update({model_idx: {}})
            res_idx = int(tform_fp.name.split(".")[2].strip("R"))
            model_res_data = read_elastix_intermediate_transform_data(tform_fp)
            if model_res_data:
                all_tform_data[model_idx].update({res_idx: model_res_data})
    return all_tform_data


def create_iteration_plot(iteration_dict: dict[str, np.ndarray], plot_title: str) -> plt.Figure:
    """
    Generate a multi-panel plot of the elastix iteration info.

    Parameters
    ----------
    iteration_dict: Dict[str, np.ndarray]
        dict containing keys of the data in the information: iteration, metric, time, etc.
    plot_title: str
        Main title of the plot

    Returns
    -------
    fig: plt.Figure
        Matplotlib figure object on the multi-panel plot

    """
    fig, ((plt1, plt2), (plt3, plt4), (plt5, plt6)) = plt.subplots(3, 2, sharex=True, figsize=(8, 6))
    fig.suptitle(plot_title)
    fig.subplots_adjust(hspace=0.3, wspace=0.3)
    plt_pos = {
        "metric": plt1,
        "time[a]": plt2,
        "step_size": plt3,
        "gradient": plt4,
        "iter_time": plt5,
    }

    for k, v in iteration_dict.items():
        if k == "iteration":
            continue
        x_data = iteration_dict["iteration"]
        y_data = v
        x_name = "iteration"
        y_name = k
        plt_pos[y_name].plot(x_data, y_data)
        plt_pos[y_name].set(xlabel=x_name, ylabel=y_name)
        if k in ["step_size", "gradient"]:
            plt_pos[y_name].set_yscale("log")

    plt6.axis("off")

    return fig


def write_iteration_plots(
    all_iteration_data: dict[int, dict[int, dict[str, np.ndarray]]],
    data_key: str,
    output_dir: str | Path,
) -> None:
    """
    Write all plots for an elastix output folder to a folder.

    Parameters
    ----------
    all_iteration_data: Dict[int, Dict[int, Dict[str, np.ndarray]]]
        Data for each registration. Keys are 0, 1, 2 for first transform, second transform, etc.
        sub-keys of each top level key are resolution 0, 1, 2, etc.
    data_key: str
        bit of text indicating which images are registered
    output_dir: str or Path
        Output path of the registration

    Returns
    -------
    None

    """
    for model_idx, model_data in all_iteration_data.items():
        for res_idx, res_data in model_data.items():
            plot_title = f"Registration info for {data_key}\ntransform index {model_idx}\nresolution {res_idx}"
            output_filepath = Path(output_dir) / f"IterationPlot.{model_idx}.R{res_idx}.png"
            out_fig = create_iteration_plot(res_data, plot_title)
            out_fig.savefig(str(output_filepath))
            plt.close(out_fig)
