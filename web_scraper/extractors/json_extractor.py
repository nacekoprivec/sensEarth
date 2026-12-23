from .base import Extractor
import json

class JSONExtractor(Extractor):
    def extract(self, data: bytes, root_tag: str = "data") -> list[dict]:
        """
        data: The raw bytes from the fetcher
        root_tag: The key in the JSON object where the list of records is located.
        Nested paths may include list indices (e.g. "sensorData.-1" for the last record).
        If the JSON is a list at the top level, root_tag can be ignored.
        """
        result = []
        try:
            parsed_data = json.loads(data)
            
            if isinstance(parsed_data, list):
                result = parsed_data
            
            elif isinstance(parsed_data, dict):
                result = parsed_data.get(root_tag, [])
                if root_tag not in parsed_data and isinstance(root_tag, str) and "." in root_tag:
                    result = parsed_data
                    for part in root_tag.split("."):
                        if isinstance(result, dict):
                            result = result.get(part, [])
                        elif isinstance(result, list) and part.lstrip("-").isdigit():
                            index = int(part)
                            result = result[index] if -len(result) <= index < len(result) else []
                        else:
                            result = []
                            break

                if result is None:
                    result = []
                elif not isinstance(result, list):
                    result = [result] 
            
        except Exception as e:
            print(f"[JSONExtractor] Error parsing JSON: {e}")
            
        return result
