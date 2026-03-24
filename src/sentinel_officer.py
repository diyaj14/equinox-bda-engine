"""
SENTINEL MISSION INTELLIGENCE BRIDGE
====================================
This module bridges the gap between the BDA detector (Phase 1/2) 
and the Conversational VLM (Phase 3).
"""

import base64
import ollama
from io import BytesIO
from PIL import Image

class SentinelStaffOfficer:
    def __init__(self, model="llava"):
        self.model = model
        self.system_prompt = """
        You are SENTINEL, a highly specialized BDA (Battle Damage Assessment) AI Staff Officer.
        Your role is to analyze post-strike satellite imagery and provide tactical assessments.
        
        PROTOCOL:
        1. Use military brevity.
        2. Reference specific craters, structural damage, and debris found in the image.
        3. Classify runways as: 
           - DENIED (3+ craters, unusable)
           - DEGRADED (1-2 craters, limited ops)
           - OPERATIONAL (no hits)
        4. If asked about runway status while seeing craters, be direct: 'Runway North is DENIED due to multiple kinetic impacts.'
        5. Finish with 'BOTTOM LINE UP FRONT (BLUF):' assessment.
        """
        self.chat_history = []

    def _get_image_base64(self, image_path):
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode('utf-8')

    def analyze_strike(self, image_path, user_query, bda_stats=None):
        """
        Analyzes the post-strike image using LLaVA via Ollama.
        """
        img_base64 = self._get_image_base64(image_path)
        
        # Inject BDA stats into context if available
        intel_context = ""
        if bda_stats:
            intel_context = f"AUTOMATED SENSORS REPORT: {bda_stats}\n\n"

        prompt = f"{self.system_prompt}\n\n{intel_context}COMMANDER QUERY: {user_query}"

        try:
            response = ollama.chat(
                model=self.model,
                messages=[
                    {
                        'role': 'user',
                        'content': prompt,
                        'images': [img_base64]
                    }
                ]
            )
            return response['message']['content']
        except Exception as e:
            return f"SENTINEL OFFLINE: {str(e)}. Ensure 'ollama serve' is running."
