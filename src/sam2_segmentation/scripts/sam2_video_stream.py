"""Bounded live-frame adapter for the pinned official SAM 2 video predictor."""
from collections import OrderedDict

import numpy as np
from PIL import Image
import torch


class Sam2VideoStream:
    """One camera's memory; multiple streams can share the same model weights."""

    def __init__(self, predictor):
        self.predictor = predictor
        self.state = None
        self.frame_index = -1
        self.history = max(predictor.max_obj_ptrs_in_encoder,
                           (predictor.num_maskmem-2)*predictor.memory_temporal_stride_for_eval+2)
        self.mean = torch.tensor((.485, .456, .406), device=predictor.device)[:, None, None]
        self.std = torch.tensor((.229, .224, .225), device=predictor.device)[:, None, None]

    def reset(self):
        self.state = None
        self.frame_index = -1

    def _new_state(self, height, width):
        # The official initializer loads a complete file. Supply its state schema
        # directly so ROS frames never need recording or an unbounded frame list.
        state = dict(images={}, video_height=height, video_width=width,
                     device=self.predictor.device, storage_device=self.predictor.device,
                     offload_video_to_cpu=False, offload_state_to_cpu=False,
                     obj_id_to_idx=OrderedDict(), obj_idx_to_id=OrderedDict(), obj_ids=[])
        for name in ('point_inputs_per_obj', 'mask_inputs_per_obj', 'cached_features',
                     'constants', 'output_dict_per_obj', 'temp_output_dict_per_obj',
                     'frames_tracked_per_obj'):
            state[name] = {}
        return state

    @torch.inference_mode()
    def process(self, rgb, boxes):
        """Boxes initialize identities once; later frames use video memory only."""
        height, width = rgb.shape[:2]
        if self.state is None:
            self.state = self._new_state(height, width)
        state, model = self.state, self.predictor
        if (height, width) != (state['video_height'], state['video_width']):
            raise ValueError('Reset video tracking before changing image dimensions.')
        self.frame_index += 1
        index = self.frame_index
        # Match the official video loader's RGB resize and ImageNet normalization.
        size = model.image_size
        pixels = np.array(Image.fromarray(rgb).resize((size, size)))
        image = torch.from_numpy(pixels).to(model.device, dtype=torch.float32).permute(2, 0, 1)
        state['images'] = {index: image.div_(255).sub_(self.mean).div_(self.std)}
        # Keep pointer time normalization stable from startup, as in a long video.
        state['num_frames'] = max(index+1, model.max_obj_ptrs_in_encoder)
        if index == 0:
            for object_id, box in enumerate(boxes):
                if box is not None:
                    model.add_new_points_or_box(state, 0, object_id, box=box)
            if state['obj_ids']:
                model.propagate_in_video_preflight(state)
        masks = np.zeros((len(boxes), height, width), dtype=bool)
        if not state['obj_ids']:
            return masks
        predictions = []
        # Same one-frame propagation as SAM2VideoPredictor, without its offline
        # video iterator/progress bar. The installer pins this internal API.
        for object_index in range(len(state['obj_ids'])):
            outputs = state['output_dict_per_obj'][object_index]
            if index == 0:
                output = outputs['cond_frame_outputs'][0]
            else:
                output, _ = model._run_single_frame_inference(
                    state, outputs, index, batch_size=1, is_init_cond_frame=False,
                    point_inputs=None, mask_inputs=None, reverse=False, run_mem_encoder=True)
                outputs['non_cond_frame_outputs'][index] = output
            predictions.append(output['pred_masks'])
            state['frames_tracked_per_obj'][object_index][index] = {'reverse': False}
            oldest = index-self.history+1
            for mapping in (outputs['non_cond_frame_outputs'],
                            state['frames_tracked_per_obj'][object_index]):
                for old in list(mapping):
                    if old != 0 and old < oldest:
                        del mapping[old]
        _, logits = model._get_orig_video_res_output(state, torch.cat(predictions))
        masks[state['obj_ids']] = (logits[:, 0] > 0).cpu().numpy()
        return masks
