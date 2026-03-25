"""
EQUINOX MODULE 6: Metadata & Provenance Verification
=====================================================
Checks EXIF metadata for integrity and consistency.
Manipulated images often have stripped, inconsistent, or 
fabricated metadata.

FREE: Pillow + piexif. No paid dependencies.
"""

from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
import json
from datetime import datetime


class MetadataVerifier:
    """Verifies image metadata integrity for satellite imagery."""
    
    def __init__(self):
        self.suspicious_software = [
            'photoshop', 'gimp', 'paint.net', 'affinity',
            'pixlr', 'snapseed', 'lightroom', 'canva',
            'stable diffusion', 'midjourney', 'dall-e',
            'comfyui', 'automatic1111'
        ]
    
    def extract_metadata(self, image_path):
        """Extract all available EXIF metadata."""
        try:
            image = Image.open(image_path)
            exif_data = image._getexif()
            
            if exif_data is None:
                return None, {
                    'has_exif': False,
                    'flag': '🟠 WARNING — No EXIF data (possibly stripped during manipulation)'
                }
            
            metadata = {}
            for tag_id, value in exif_data.items():
                tag_name = TAGS.get(tag_id, f'Unknown_{tag_id}')
                try:
                    metadata[tag_name] = str(value)
                except:
                    metadata[tag_name] = repr(value)
            
            return metadata, {'has_exif': True, 'num_fields': len(metadata)}
            
        except Exception as e:
            return None, {'has_exif': False, 'error': str(e)}
    
    def verify_integrity(self, image_path):
        """
        Run all metadata integrity checks.
        
        Returns:
            result: dict with all findings and overall verdict
        """
        metadata, extract_info = self.extract_metadata(image_path)
        
        checks = {
            'exif_present': extract_info.get('has_exif', False),
            'software_check': self._check_software(metadata),
            'timestamp_check': self._check_timestamps(metadata),
            'dimension_check': self._check_dimensions(image_path),
            'format_check': self._check_format_consistency(image_path)
        }
        
        # Count red flags
        red_flags = sum(1 for v in checks.values() if isinstance(v, dict) and v.get('suspicious', False))
        
        overall = {
            'checks': checks,
            'metadata_fields': metadata,
            'red_flag_count': red_flags,
            'verdict': self._overall_verdict(checks, red_flags)
        }
        
        return overall
    
    def _check_software(self, metadata):
        """Check if image was processed by known editing software."""
        if not metadata:
            # Satellite providers routinely strip EXIF — absent metadata is NOT suspicious
            return {'suspicious': False, 'reason': 'No metadata (normal for satellite imagery)'}

        software_field = metadata.get('Software', '').lower()

        for sus_sw in self.suspicious_software:
            if sus_sw in software_field:
                return {
                    'suspicious': True,
                    'software_detected': metadata.get('Software', 'Unknown'),
                    'reason': f'Editing software detected: {sus_sw}'
                }

        return {
            'suspicious': False,
            'software': metadata.get('Software', 'Not specified')
        }
    
    def _check_timestamps(self, metadata):
        """Check timestamp consistency."""
        if not metadata:
            return {'suspicious': False, 'reason': 'No metadata (normal for satellite imagery)'}

        timestamps = {}
        for key in ['DateTime', 'DateTimeOriginal', 'DateTimeDigitized']:
            if key in metadata:
                timestamps[key] = metadata[key]

        if len(timestamps) == 0:
            # Satellite imagery without timestamps is completely normal
            return {'suspicious': False, 'reason': 'No timestamps (normal for satellite imagery)'}

        if len(timestamps) >= 2:
            # Only suspicious if BOTH are present AND they disagree
            values = list(timestamps.values())
            if len(set(values)) > 1:
                return {
                    'suspicious': True,
                    'reason': 'Inconsistent timestamps detected',
                    'timestamps': timestamps
                }

        return {'suspicious': False, 'timestamps': timestamps}
    
    def _check_dimensions(self, image_path):
        """Check if image dimensions are consistent with satellite imagery."""
        image = Image.open(image_path)
        w, h = image.size
        
        # Satellite images are typically square or near-square, 
        # and at standard resolutions
        aspect_ratio = max(w, h) / min(w, h)
        
        return {
            'suspicious': aspect_ratio > 3.0,  # Extreme aspect ratio = unusual for satellite
            'width': w,
            'height': h,
            'aspect_ratio': round(aspect_ratio, 2)
        }
    
    def _check_format_consistency(self, image_path):
        """Check if file format headers are consistent."""
        image = Image.open(image_path)
        declared_format = image.format
        
        # Check if extension matches content
        ext = image_path.lower().split('.')[-1]
        format_map = {'jpg': 'JPEG', 'jpeg': 'JPEG', 'png': 'PNG', 
                      'tif': 'TIFF', 'tiff': 'TIFF', 'bmp': 'BMP'}
        expected = format_map.get(ext, ext.upper())
        
        mismatch = declared_format != expected if declared_format else True
        
        return {
            'suspicious': mismatch,
            'declared_format': declared_format,
            'extension': ext,
            'reason': 'Format/extension mismatch' if mismatch else 'Consistent'
        }
    
    def _overall_verdict(self, checks, red_flags):
        if red_flags >= 3:
            return "🔴 CRITICAL — Multiple metadata integrity failures"
        elif red_flags >= 2:
            return "🟠 WARNING — Metadata inconsistencies detected"
        elif red_flags >= 1:
            return "🟡 NOTICE — Minor metadata anomaly"
        else:
            return "✅ CLEAN — Metadata integrity verified"
