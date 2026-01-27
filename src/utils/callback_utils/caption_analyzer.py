import re
from typing import Optional


class CaptionAnalyzer:
    """Analyzes and compares captions for differences."""

    @staticmethod
    def caption_difference(gt_caption: str, retrieved_caption: Optional[str]) -> str:
        """
        Compare ground truth and retrieved captions to find differences.

        Args:
            gt_caption: Ground truth caption
            retrieved_caption: Retrieved caption to compare against

        Returns:
            String describing the differences, or "N/A" if retrieved_caption is None
        """
        if retrieved_caption is None:
            return "N/A"

        pattern = r"the image is a (\w+) colored (\w+) with a (\w+) background, in the (\w+ \w+) section"
        gt_match = re.match(pattern, gt_caption)
        ret_match = re.match(pattern, retrieved_caption)

        if not gt_match or not ret_match:
            return "Could not parse captions"

        gt_color, gt_shape, gt_bg, gt_region = gt_match.groups()
        ret_color, ret_shape, ret_bg, ret_region = ret_match.groups()

        diffs = []
        if gt_color != ret_color:
            diffs.append(f"color: {gt_color} vs {ret_color}")
        if gt_shape != ret_shape:
            diffs.append(f"shape: {gt_shape} vs {ret_shape}")
        if gt_bg != ret_bg:
            diffs.append(f"background: {gt_bg} vs {ret_bg}")
        if gt_region != ret_region:
            diffs.append(f"region: {gt_region} vs {ret_region}")

        return "; ".join(diffs) if diffs else "No difference"
