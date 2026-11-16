"""BDRoad-Sense-Sylhet: dashcam hazard alerts, GPS hazard map and maintenance reports.

All logic for thesis Modules 2 to 4 lives in this package. The OpenCV app
(apps/run_dashcam.py) and the Streamlit dashboard (apps/dashboard) are thin
front ends over it.
"""

import os

# These two settings must be in place before Ultralytics is imported anywhere.
# YOLO_OFFLINE: Ultralytics does not contact the internet (no anonymous usage
#   statistics, no update or download attempts). The system must work offline
#   in a car, and dashcam data is private.
# YOLO_AUTOINSTALL: Ultralytics may not install extra packages on its own;
#   everything needed is listed in pyproject.toml.
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

__version__ = "0.1.0"
