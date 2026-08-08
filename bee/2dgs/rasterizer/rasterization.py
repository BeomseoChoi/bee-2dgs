from __future__ import annotations

import torch
import torch.nn.functional as F

from ...utils.types import NamedDict

from . import bee_rasterizer_cuda as bee_cuda
from ..loader import camera_loader
from ..loader import gaussian_loader

class RasterizeGaussian2DFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        xyz: torch.Tensor,
        quat_raw: torch.Tensor,
        log_scale: torch.Tensor,
        sh_coeffs: torch.Tensor,
        opacity_logits: torch.Tensor,
        R_c2w: torch.Tensor,
        t_c2w: torch.Tensor,
        focal_length_x: torch.Tensor,
        focal_length_y: torch.Tensor,
        principal_x: torch.Tensor,
        principal_y: torch.Tensor,
        background: torch.Tensor,
        ndc_xy_dummy: torch.Tensor,
        settings: NamedDict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        
        n_gaussians = int(xyz.shape[0])
        n_cameras = int(R_c2w.shape[0])
        width = int(settings.width)
        height = int(settings.height)
        max_coefficients = (int(settings.max_sh_degree) + 1) ** 2

        device = xyz.device
        stream = torch.cuda.current_stream(device)
        
        map_shape = (n_cameras, height, width)
        vec3_map_shape = map_shape + (3,)
        scalar_map_shape = map_shape
        batched_gaussian_buf_shape = (n_cameras, n_gaussians)

        expected_shapes = {
            "xyz": (n_gaussians, 3),
            "quat_raw": (n_gaussians, 4),
            "log_scale": (n_gaussians, 2),
            "sh_coeffs": (n_gaussians, max_coefficients, 3),
            "opacity_logits": (n_gaussians, 1),
            "R_c2w": (n_cameras, 3, 3),
            "t_c2w": (n_cameras, 3),
            "focal_length_x": (n_cameras,),
            "focal_length_y": (n_cameras,),
            "principal_x": (n_cameras,),
            "principal_y": (n_cameras,),
            "background": (3,),
            "ndc_xy_dummy": (n_cameras, n_gaussians, 2)
        }
        
        tensors = {
            "xyz": xyz,
            "quat_raw": quat_raw,
            "log_scale": log_scale,
            "sh_coeffs": sh_coeffs,
            "opacity_logits": opacity_logits,
            "R_c2w": R_c2w,
            "t_c2w": t_c2w,
            "focal_length_x": focal_length_x,
            "focal_length_y": focal_length_y,
            "principal_x": principal_x,
            "principal_y": principal_y,
            "background": background,
            "ndc_xy_dummy": ndc_xy_dummy
        }

        for name, tensor in tensors.items():
            assert tensor.is_cuda
            assert tensor.dtype == torch.float32
            assert tensor.is_contiguous()
            assert tensor.shape == expected_shapes[name]

        ndc_xy_dummy.zero_() # just to get gradient from backward.
        out_rgb = torch.zeros(*vec3_map_shape, dtype=torch.float32, device=device)
        final_transmittance = torch.zeros(*scalar_map_shape, dtype=torch.float32, device=device)
        out_normal_map = torch.zeros(*vec3_map_shape, dtype=torch.float32, device=device)
        out_depth_denominator = torch.zeros(*scalar_map_shape, dtype=torch.float32, device=device)
        out_depth_numerator = torch.zeros(*scalar_map_shape, dtype=torch.float32, device=device)
        out_depth_second_moment = torch.zeros(*scalar_map_shape, dtype=torch.float32, device=device)
        out_radius = torch.zeros(*batched_gaussian_buf_shape, dtype=torch.int32, device=device)
        processed_end = torch.zeros(*scalar_map_shape, dtype=torch.uint32, device=device)
        n_contributors = torch.zeros(*scalar_map_shape, dtype=torch.uint32, device=device)
        
        diagnosis: bool = True
        gaussian_activity_flags = torch.zeros(n_gaussians, dtype=torch.int32, device=device)

        quat_unit = F.normalize(quat_raw, dim=-1).contiguous()
        scale = torch.exp(log_scale).contiguous()

        gaussian_args = (
            int(xyz.shape[0]),
            xyz.data_ptr(),
            quat_unit.data_ptr(),
            scale.data_ptr(),
            sh_coeffs.data_ptr(),
            int(settings.max_sh_degree),
            int(settings.active_sh_degree),
            opacity_logits.data_ptr()
        )

        camera_args = (
            n_cameras,
            R_c2w.data_ptr(),
            t_c2w.data_ptr(),
            focal_length_x.data_ptr(),
            focal_length_y.data_ptr(),
            principal_x.data_ptr(),
            principal_y.data_ptr()
        )

        buffer_args = (
            out_rgb.data_ptr(),
            final_transmittance.data_ptr(),
            out_normal_map.data_ptr(),
            out_depth_denominator.data_ptr(),
            out_depth_numerator.data_ptr(),
            out_depth_second_moment.data_ptr(),
            out_radius.data_ptr(),
            processed_end.data_ptr(),
            n_contributors.data_ptr()
        )

        debug_args = (
            gaussian_activity_flags.data_ptr() if diagnosis else 0,
        )

        workspace_handle = bee_cuda.rasterize_gaussian2d_forward(
            settings,
            *gaussian_args,
            *camera_args,           
            background.data_ptr(),
            *buffer_args,
            *debug_args,
            device.index,
            stream.cuda_stream,
        )

        if workspace_handle == 0:
            raise RuntimeError("CUDA forward did not return a backward workspace")

        ctx.workspace_handle = int(workspace_handle) # GPU pointer
        ctx.settings = settings
        ctx.save_for_backward(
            xyz,
            quat_raw,
            quat_unit,
            scale,
            sh_coeffs,
            opacity_logits,
            R_c2w,
            t_c2w,
            focal_length_x,
            focal_length_y,
            principal_x,
            principal_y,
            background,
            final_transmittance,
            processed_end,
            n_contributors
        )
        

        return (
            out_rgb,
            out_normal_map,
            out_depth_denominator,
            out_depth_numerator,
            out_depth_second_moment,
            out_radius
        )

    @staticmethod
    def backward(
        ctx,
        grad_out_rgb: torch.Tensor | None,
        grad_out_normal: torch.Tensor | None,
        grad_out_depth_denominator: torch.Tensor | None,
        grad_out_depth_numerator: torch.Tensor | None,
        grad_out_depth_second_moment: torch.Tensor | None,
        grad_out_radius: torch.Tensor | None):
        (
            xyz,
            quat_raw,
            quat_unit,
            scale,
            sh_coeffs,
            opacity_logits,
            R_c2w,
            t_c2w,
            focal_length_x,
            focal_length_y,
            principal_x,
            principal_y,
            background,
            final_transmittance,
            processed_end,
            n_contributors
        ) = ctx.saved_tensors
        
        settings = ctx.settings
        n_gaussians = int(xyz.shape[0])
        n_cameras = int(R_c2w.shape[0])
        height = int(settings.height)
        width = int(settings.width)
        max_coefficients = (int(settings.max_sh_degree) + 1) ** 2

        device = xyz.device
        stream = torch.cuda.current_stream(xyz.device)
        
        map_shape = (n_cameras, height, width)
        vec3_map_shape = map_shape + (3,)
        scalar_map_shape = map_shape
        batched_gaussian_buf_shape = (n_cameras, n_gaussians)

        expected_shapes = {
            "xyz": (n_gaussians, 3),
            "quat_raw": (n_gaussians, 4),
            "quat_unit": (n_gaussians, 4),
            "scale": (n_gaussians, 2),
            "sh_coeffs": (n_gaussians, max_coefficients, 3),
            "opacity_logits": (n_gaussians, 1),
            "R_c2w": (n_cameras, 3, 3),
            "t_c2w": (n_cameras, 3),
            "focal_length_x": (n_cameras,),
            "focal_length_y": (n_cameras,),
            "principal_x": (n_cameras,),
            "principal_y": (n_cameras,),
            "background": (3,),
            "final_transmittance": scalar_map_shape,
            "processed_end": scalar_map_shape,
            "n_contributors": scalar_map_shape
        }
        
        tensors = {
            "xyz": xyz,
            "quat_raw": quat_raw,
            "quat_raw": quat_unit,
            "scale": scale,
            "sh_coeffs": sh_coeffs,
            "opacity_logits": opacity_logits,
            "R_c2w": R_c2w,
            "t_c2w": t_c2w,
            "focal_length_x": focal_length_x,
            "focal_length_y": focal_length_y,
            "principal_x": principal_x,
            "principal_y": principal_y,
            "background": background,
            "final_transmittance": final_transmittance,
            "processed_end": processed_end,
            "n_contributors": n_contributors
        }

        for name, tensor in tensors.items():
            assert tensor.is_cuda
            # assert tensor.dtype != torch.float32
            assert tensor.is_contiguous()
            assert tensor.shape == expected_shapes[name]

        if grad_out_rgb is None:
            grad_out_rgb = torch.zeros(*vec3_map_shape, dtype=torch.float32, device=device)
        else:
            grad_out_rgb = grad_out_rgb.contiguous()

        if grad_out_normal is None:
            grad_out_normal = torch.zeros(*vec3_map_shape, dtype=torch.float32, device=device)
        else:
            grad_out_normal = grad_out_normal.contiguous()

        if grad_out_depth_denominator is None:
            grad_out_depth_denominator = torch.zeros(*scalar_map_shape, dtype=torch.float32, device=device)
        else:
            grad_out_depth_denominator = grad_out_depth_denominator.contiguous()

        if grad_out_depth_numerator is None:
            grad_out_depth_numerator = torch.zeros(*scalar_map_shape, dtype=torch.float32, device=device)
        else:
            grad_out_depth_numerator = grad_out_depth_numerator.contiguous()

        if grad_out_depth_second_moment is None:
            grad_out_depth_second_moment = torch.zeros(*scalar_map_shape, dtype=torch.float32, device=device)
        else:
            grad_out_depth_second_moment = grad_out_depth_second_moment.contiguous()

        grad_xyz = torch.zeros_like(xyz)
        grad_quat_raw = torch.zeros_like(quat_raw)
        grad_log_scale = torch.zeros_like(scale)
        grad_sh_coeffs = torch.zeros_like(sh_coeffs)
        grad_opacity_logits = torch.zeros_like(opacity_logits)
        grad_ndc_xy = torch.zeros(batched_gaussian_buf_shape + (2,), dtype=torch.float32, device=device)

        gaussian_args = (
            n_gaussians,
            xyz.data_ptr(),
            quat_raw.data_ptr(),
            quat_unit.data_ptr(),
            scale.data_ptr(),
            sh_coeffs.data_ptr(),
            int(settings.max_sh_degree),
            int(settings.active_sh_degree),
            opacity_logits.data_ptr()
        )

        camera_args = (
            n_cameras,
            R_c2w.data_ptr(),
            t_c2w.data_ptr(),
            focal_length_x.data_ptr(),
            focal_length_y.data_ptr(),
            principal_x.data_ptr(),
            principal_y.data_ptr()
        )

        gradient_args = (
            grad_out_rgb.data_ptr(),
            grad_out_normal.data_ptr(),
            grad_out_depth_denominator.data_ptr(),
            grad_out_depth_numerator.data_ptr(),
            grad_out_depth_second_moment.data_ptr()
        )

        saved_bufer_args = (
            final_transmittance.data_ptr(),
            processed_end.data_ptr(),
            n_contributors.data_ptr()
        )

        buffer_args = (
            grad_xyz.data_ptr(),
            grad_quat_raw.data_ptr(),
            grad_log_scale.data_ptr(),
            grad_sh_coeffs.data_ptr(),
            grad_opacity_logits.data_ptr(),
            grad_ndc_xy.data_ptr()
        )

        bee_cuda.rasterize_gaussian2d_backward(
            settings,
            *gaussian_args,
            *camera_args,
            int(ctx.workspace_handle),
            background.data_ptr(),
            *saved_bufer_args,
            *gradient_args,
            *buffer_args,
            
            device.index,
            stream.cuda_stream,
        )
        ctx.workspace_handle = 0

        return (
            grad_xyz,
            grad_quat_raw,
            grad_log_scale,
            grad_sh_coeffs,
            grad_opacity_logits,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            grad_ndc_xy,
            None,
        )

def rasterize_gaussian2d(
    gaussians: gaussian_loader.GaussianTensor,
    cameras: camera_loader.CameraTensor,
    background: torch.Tensor,
    ndc_xy_dummy: torch.Tensor,
    raster_settings: NamedDict,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor
]:
    rgb, normal_numerator, depth_denominator, depth_numerator, depth_second_moment, radius = RasterizeGaussian2DFunction.apply(
        gaussians.xyz,
        gaussians.quat,
        gaussians.log_scale,
        gaussians.sh_coeffs,
        gaussians.opacity_logits,
        cameras.R_c2w,
        cameras.t_c2w,
        cameras.focal_length_x,
        cameras.focal_length_y,
        cameras.principal_x,
        cameras.principal_y,
        background,
        ndc_xy_dummy,
        raster_settings
    )

    epsilon = 1e-8
    safe_denominator = depth_denominator.clamp_min(epsilon)

    depth = depth_numerator / safe_denominator
    normal = normal_numerator / safe_denominator.unsqueeze(-1)
    normal = F.normalize(normal, dim=-1, eps=epsilon)
    distortion = depth_denominator * depth_second_moment - depth_numerator.square()

    return rgb, depth, normal, distortion, depth_denominator, radius
    