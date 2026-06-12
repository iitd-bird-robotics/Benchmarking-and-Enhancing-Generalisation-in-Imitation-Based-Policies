import pytest
import pybullet as p
import pybullet_data

SHAPE_META = {
    'action': {'shape': (7,)},
    'obs': {
        'camera_image': {'shape': (84, 84, 3)},
        'camera_wrist_image': {'shape': (84, 84, 3)},
        'robot0_eef_pos': {'shape': (3,)},
        'robot0_eef_quat': {'shape': (4,)},
        'robot0_eef_gpos': {'shape': (2,)}
    }
}


@pytest.fixture(scope="session")
def env_session():
    """Create the physics server connection once for the whole session."""
    # This is the crucial check: If already connected, use that ID
    if p.getConnectionInfo()['isConnected']:
        client_id = 0  # Default ID
    else:
        client_id = p.connect(p.GUI)

    if client_id < 0:
        raise RuntimeError("PyBullet failed to connect to GUI")

    p.setAdditionalSearchPath(pybullet_data.getDataPath())

    yield client_id

    # Proper teardown to avoid SegFaults
    p.disconnect(client_id)

