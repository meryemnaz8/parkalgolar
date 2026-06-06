#!/usr/bin/env python3
"""
Park Slot Manager Node
- OSM'den park1..park9 slotlarını okur (4 köşeli way)
- /astrid/slam/obstacle_locations  -> geometry_msgs/Pose -> slot içinde engel varsa park yapılamaz
- /astrid/perception/traffic_sign  -> JSON: [["park"|"parkYasak", dist], ...]
  + /carla/hero/odometry            -> araca en yakın slota levhayı ata
- Çıktı: /astrid/perception/park_line  "Slot 1: park yapılabilir | Slot 2: park yapılamaz ..."
"""

import json
import math
import os

import numpy as np
import rclpy
import xml.etree.ElementTree as ET
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from shapely.geometry import Point, Polygon

from geometry_msgs.msg import Pose
from nav_msgs.msg import Odometry
from std_msgs.msg import String


class ParkSlotManager(Node):
    def __init__(self):
        super().__init__('park_slot_manager')

        self.declare_parameter('osm_path', '')
        self.declare_parameter('obstacle_distance_threshold', 4.0)
        self.declare_parameter('sign_match_distance_threshold', 20.0)
        self.declare_parameter('publish_rate', 1.0)

        osm_path      = self.get_parameter('osm_path').value
        self.obs_thr  = self.get_parameter('obstacle_distance_threshold').value
        self.sign_thr = self.get_parameter('sign_match_distance_threshold').value
        rate          = self.get_parameter('publish_rate').value

        if not osm_path or not os.path.exists(osm_path):
            self.get_logger().error(f'OSM dosyası bulunamadı: {osm_path}')
            raise RuntimeError('osm_path parametresi gerekli')

        self.park_slots = self._load_park_slots(osm_path)
        self.get_logger().info(
            f'{len(self.park_slots)} park slotu yüklendi: {sorted(self.park_slots.keys())}'
        )

        self.slot_obstacle: dict[str, bool]   = {k: False for k in self.park_slots}
        self.slot_sign: dict[str, str | None] = {k: None  for k in self.park_slots}

        self.vehicle_x: float    = 0.0
        self.vehicle_y: float    = 0.0
        self.vehicle_yaw: float  = 0.0
        self.vehicle_ready: bool = False

        sensor_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=10)
        rel_qos    = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,     depth=10)

        self.create_subscription(Pose,     '/astrid/slam/obstacle_locations',
                                 self._cb_obstacle, sensor_qos)
        self.create_subscription(Odometry, '/carla/hero/odometry',
                                 self._cb_odom, sensor_qos)
        self.create_subscription(String,   '/astrid/perception/traffic_sign',
                                 self._cb_traffic_sign, rel_qos)

        self.pub = self.create_publisher(String, '/astrid/perception/park_line', rel_qos)
        self.create_timer(1.0 / rate, self._publish_status)

        self.get_logger().info('ParkSlotManager hazır.')

    # ── OSM ──────────────────────────────────────────────────────────────────
    def _load_park_slots(self, osm_path: str) -> dict:
        tree = ET.parse(osm_path)
        root = tree.getroot()

        node_map: dict[str, tuple[float, float]] = {}
        for node in root.findall('node'):
            nid  = node.get('id')
            tags = {t.get('k'): t.get('v') for t in node.findall('tag')}
            if 'local_x' in tags and 'local_y' in tags:
                node_map[nid] = (float(tags['local_x']), float(tags['local_y']))

        slots = {}
        for way in root.findall('way'):
            tags  = {t.get('k'): t.get('v') for t in way.findall('tag')}
            wtype = tags.get('type', '')
            if not (wtype.startswith('park') and not wtype.startswith('park_')):
                continue
            try:
                num = int(wtype.replace('park', ''))
            except ValueError:
                continue

            nds     = [n.get('ref') for n in way.findall('nd')]
            corners = [node_map[n] for n in nds if n in node_map]
            if len(corners) < 3:
                continue

            cx = float(np.mean([c[0] for c in corners]))
            cy = float(np.mean([c[1] for c in corners]))

            slots[wtype] = {
                'slot_num': num,
                'corners':  corners,
                'center':   (cx, cy),
                'polygon':  Polygon(corners),
            }
        return slots

    # ── Callbacks ─────────────────────────────────────────────────────────────
    def _cb_odom(self, msg: Odometry):
        self.vehicle_x = msg.pose.pose.position.x
        self.vehicle_y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.vehicle_yaw = math.atan2(siny, cosy)
        self.vehicle_ready = True

    def _cb_obstacle(self, msg: Pose):
        ox, oy = msg.position.x, msg.position.y
        pt = Point(ox, oy)

        # Önce polygon içinde mi?
        for slot_name, slot in self.park_slots.items():
            if slot['polygon'].contains(pt):
                self.slot_obstacle[slot_name] = True
                self.get_logger().info(f'Engel içeride: {slot_name} (x={ox:.2f}, y={oy:.2f})')
                return

        # İçinde değilse en yakın tek slota ata (threshold içindeyse)
        best_slot = None
        best_dist = float('inf')
        for slot_name, slot in self.park_slots.items():
            d = slot['polygon'].distance(pt)
            if d < best_dist:
                best_dist = d
                best_slot = slot_name

        if best_slot and best_dist < self.obs_thr:
            self.slot_obstacle[best_slot] = True
            self.get_logger().info(
                f'Engel en yakın slota atandı: {best_slot} '
                f'(x={ox:.2f}, y={oy:.2f}, d_poly={best_dist:.2f}m)'
            )
        else:
            self.get_logger().warn(
                f'Engel hiçbir slota eşleşmedi (x={ox:.2f}, y={oy:.2f}), '
                f'en yakın={best_slot}, d_poly={best_dist:.2f}m'
            )

    def _cb_traffic_sign(self, msg: String):
        if not self.vehicle_ready:
            return

        try:
            detections = json.loads(msg.data)
        except (json.JSONDecodeError, TypeError):
            return

        if not isinstance(detections, list) or len(detections) == 0:
            return

        for det in detections:
            if not (isinstance(det, list) and len(det) >= 2):
                continue
            sign_type = det[0]
            if sign_type not in ('park', 'parkYasak'):
                continue

            depth = float(det[1])
            # Araç yönü + mesafe ile levhanın tahmini 2D pozisyonu
            sign_x = self.vehicle_x + depth * math.cos(self.vehicle_yaw)
            sign_y = self.vehicle_y + depth * math.sin(self.vehicle_yaw)

            best_slot, best_dist = self._closest_slot_center(sign_x, sign_y)

            if best_dist < self.sign_thr:
                # parkYasak bir kez atandıktan sonra park ile ezilmez
                if self.slot_sign[best_slot] == 'parkYasak' and sign_type == 'park':
                    continue
                old = self.slot_sign[best_slot]
                self.slot_sign[best_slot] = sign_type
                self.get_logger().info(
                    f'Levha eşleşti: {sign_type} → {best_slot} '
                    f'(proj=({sign_x:.2f},{sign_y:.2f}), slot mesafesi={best_dist:.2f}m, önceki={old})'
                )
            else:
                self.get_logger().warn(
                    f'Levha {sign_type} için uygun slot yok '
                    f'(proj=({sign_x:.2f},{sign_y:.2f}), en yakın={best_slot}, mesafe={best_dist:.2f}m)'
                )

    # ── Yardımcı ──────────────────────────────────────────────────────────────
    def _closest_slot_center(self, x: float, y: float) -> tuple[str, float]:
        best_slot, best_dist = None, float('inf')
        for name, slot in self.park_slots.items():
            cx, cy = slot['center']
            d = math.hypot(x - cx, y - cy)
            if d < best_dist:
                best_dist = d
                best_slot = name
        return best_slot, best_dist

    # ── Publish ───────────────────────────────────────────────────────────────
    def _publish_status(self):
        lines = []
        for slot_name in sorted(self.park_slots, key=lambda s: self.park_slots[s]['slot_num']):
            num          = self.park_slots[slot_name]['slot_num']
            has_obstacle = self.slot_obstacle[slot_name]
            sign         = self.slot_sign[slot_name]

            if has_obstacle or sign == 'parkYasak':
                status = 'park yapılamaz'
            elif sign == 'park':
                status = 'park yapılabilir'
            else:
                status = 'durum bilinmiyor'

            reasons = []
            if has_obstacle:
                reasons.append('engel')
            if sign == 'parkYasak':
                reasons.append('park_Yasak levhası')
            elif sign == 'park':
                reasons.append('park levhası')

            suffix = f' [{", ".join(reasons)}]' if reasons else ''
            lines.append(f'Slot {num}: {status}{suffix}')

        output = ' | '.join(lines)
        out_msg = String()
        out_msg.data = output
        self.pub.publish(out_msg)
        self.get_logger().debug(f'Publish: {output}')


def main(args=None):
    rclpy.init(args=args)
    node = ParkSlotManager()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
