"""Data configuration settings."""

from dataclasses import dataclass


@dataclass
class DataConfig:
    """Configuration for data processing and loading."""

    # Scenario settings
    scenarios_per_type: int = 1000
    query_radius: float = 60.0

    # Temporal settings
    discrete_size: int = 10  # Hz
    past_time_horizon: int = 4  # seconds
    future_time_horizon: int = 2  # seconds

    # Agent settings
    num_agents: int = 20

    # Map element counts
    lane_num: int = 40
    route_lanes_num: int = 10
    crosswalks_num: int = 5

    # Points per map element
    lane_points_num: int = 51
    route_lanes_points_num: int = 51
    crosswalks_points_num: int = 31

    @property
    def num_past_poses(self) -> int:
        """Number of past poses based on discrete size and time horizon."""
        return self.discrete_size * self.past_time_horizon

    @property
    def num_future_poses(self) -> int:
        """Number of future poses based on discrete size and time horizon."""
        return self.discrete_size * self.future_time_horizon

    @property
    def node_size(self) -> int:
        """Total number of nodes in the graph."""
        return (
            self.crosswalks_num * (self.crosswalks_points_num - 1)
            + self.lane_num * (self.lane_points_num - 1)
            + self.route_lanes_num * (self.route_lanes_points_num - 1)
            + (self.num_agents + 1) * self.num_past_poses
        )

    @property
    def num_graph(self) -> int:
        """Total number of graphs."""
        return self.lane_num + self.route_lanes_num + self.crosswalks_num + self.num_agents + 1