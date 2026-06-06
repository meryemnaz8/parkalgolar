#!/usr/bin/env python3
"""
Park Slot Manager Node
- OSM'den park slotlarını okur (park1..park9, quadrilateral polygons)
- /astrid/slam/obstacle_locations -> hangi slotta engel var -> park_Yasak
- /astrid/perception/traffic_sign + /carla/hero/odometry ->
    levhayı en yakın park slotuna ata -> park / park_Yasak
- Sonuç: /astrid/perception/park_line'a "Slot N park yapılabilir/yapılamaz" publish
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

import xml.etree.ElementTree as ET
import numpy as np
import math
import os
from shapely.geometry import Point, Polygon

from std_msgs.msg import String
from nav_msgs.msg import Odometry
from visualization_msgs.msg import MarkerArray


# ─── Mesaj tipi: traffic_sign ────────────────────────────────────────────────
# astrid/perception/traffic_sign -> std_msgs/String varsayımı
# Gerçek msg tipi farklıysa aşağıyı güncelle
# ─────────────────────────────────────────────────────────────────────────────


class ParkSlotManager(Node):
    def __init__(self):
        super().__init__('park_slot_manager')

        # ── Parametreler ──────────────────────────────────────────────────────
        self.declare_parameter('osm_path', '')
        self.declare_parameter('obstacle_distance_threshold', 4.0)   # metre
        self.declare_parameter('sign_match_distance_threshold', 15.0) # metre
        self.declare_parameter('publish_rate', 1.0)                   # Hz

        osm_path = self.get_parameter('osm_path').value
        self.obs_thr = self.get_parameter('obstacle_distance_threshold').value
        self.sign_thr = self.get_parameter('sign_match_distance_threshold').value
        rate = self.get_parameter('publish_rate').value

        if not osm_path or not os.path.exists(osm_path):
            self.get_logger().error(f'OSM dosyası bulunamadı: {osm_path}')
            raise RuntimeError('OSM path gerekli')

        # ── OSM yükle ─────────────────────────────────────────────────────────
        self.park_slots = self._load_park_slots(osm_path)
        self.get_logger().info(
            f'{len(self.park_slots)} park slotu yüklendi: '
            f'{sorted(self.park_slots.keys())}'
        )

        # ── Durum tablosu ─────────────────────────────────────────────────────
        # Her slot için: obstacle=False, sign=None ('park'|'park_Yasak')
        self.slot_obstacle: dict[str, bool] = {k: False for k in self.park_slots}
        self.slot_sign: dict[str, str | None] = {k: None for k in self.park_slots}

        # Araç pozisyonu
        self.vehicle_x: float = 0.0
        self.vehicle_y: float = 0.0
        self.vehicle_ready: bool = False

        # ── QoS ───────────────────────────────────────────────────────────────
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            depth=10
        )
        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            depth=10
        )

        # ── Subscribers ───────────────────────────────────────────────────────
        self.sub_obstacle = self.create_subscription(
            MarkerArray,
            '/astrid/slam/obstacle_locations',
            self._cb_obstacle,
            sensor_qos
        )

        self.sub_odom = self.create_subscription(
            Odometry,
            '/carla/hero/odometry',
            self._cb_odom,
            sensor_qos
        )

        self.sub_sign = self.create_subscription(
            String,
            '/astrid/perception/traffic_sign',
            self._cb_traffic_sign,
            reliable_qos
        )

        # ── Publisher ─────────────────────────────────────────────────────────
        self.pub_park_line = self.create_publisher(
            String,
            '/astrid/perception/park_line',
            reliable_qos
        )

        # ── Timer ─────────────────────────────────────────────────────────────
        self.timer = self.create_timer(1.0 / rate, self._publish_status)

        self.get_logger().info('ParkSlotManager başlatıldı.')

    # ── OSM Parser ────────────────────────────────────────────────────────────
    def _load_park_slots(self, osm_path: str) -> dict:
        """
        OSM'den park1..park9 way'lerini okur.
        Her slot için:
          - polygon: Shapely Polygon (point-in-polygon için)
          - corners: [(x,y), ...] köşe koordinatları
          - center: (cx, cy)
          - slot_num: int (1-9)
        """
        tree = ET.parse(osm_path)
        root = tree.getroot()

        # node_id -> (local_x, local_y)
        node_map: dict[str, tuple[float, float]] = {}
        for node in root.findall('node'):
            nid = node.get('id')
            tags = {t.get('k'): t.get('v') for t in node.findall('tag')}
            if 'local_x' in tags and 'local_y' in tags:
                node_map[nid] = (float(tags['local_x']), float(tags['local_y']))

        slots = {}
        for way in root.findall('way'):
            tags = {t.get('k'): t.get('v') for t in way.findall('tag')}
            wtype = tags.get('type', '')
            if not (wtype.startswith('park') and not wtype.startswith('park_')):
                continue
            try:
                num = int(wtype.replace('park', ''))
            except ValueError:
                continue

            nds = [n.get('ref') for n in way.findall('nd')]
            corners = [node_map[n] for n in nds if n in node_map]
            if len(corners) < 3:
                continue

            cx = float(np.mean([c[0] for c in corners]))
            cy = float(np.mean([c[1] for c in corners]))

            slots[wtype] = {
                'slot_num': num,
                'corners': corners,
                'center': (cx, cy),
                'polygon': Polygon(corners),
                'way_id': way.get('id'),
            }

        return slots

    # ── Callbacks ─────────────────────────────────────────────────────────────
    def _cb_odom(self, msg: Odometry):
        self.vehicle_x = msg.pose.pose.position.x
        self.vehicle_y = msg.pose.pose.position.y
        self.vehicle_ready = True

    def _cb_obstacle(self, msg: MarkerArray):
        """
        MarkerArray: her marker bir engel kümesini temsil eder.
        marker.pose.position.x/y engel merkezini verir.
        Engel hangi slot poligonunun içindeyse o slot'u park_Yasak yap.
        """
        # Önce sıfırla
        for k in self.slot_obstacle:
            self.slot_obstacle[k] = False

        for marker in msg.markers:
            ox = marker.pose.position.x
            oy = marker.pose.position.y
            pt = Point(ox, oy)

            # Poligon içinde mi?
            for slot_name, slot in self.park_slots.items():
                if slot['polygon'].contains(pt):
                    self.slot_obstacle[slot_name] = True
                    self.get_logger().debug(
                        f'Engel {slot_name} içinde: ({ox:.2f}, {oy:.2f})'
                    )
                    break
            else:
                # Poligon içinde değilse en yakın slota mesafe ile ata
                best_slot, best_dist = self._closest_slot(ox, oy)
                if best_dist < self.obs_thr:
                    self.slot_obstacle[best_slot] = True
                    self.get_logger().debug(
                        f'Engel {best_slot} yakınında ({best_dist:.2f}m): '
                        f'({ox:.2f}, {oy:.2f})'
                    )

    def _cb_traffic_sign(self, msg: String):
        """
        Mesaj formatı varsayımı: "<sign_type> <x> <y>"
        Örn: "park 41.5 8.2" veya "park_Yasak 41.5 8.2"
        
        Eğer sadece isim geliyorsa (konum yok), araç konumuna göre en yakın slot atanır.
        """
        if not self.vehicle_ready:
            return

        parts = msg.data.strip().split()
        sign_type = parts[0] if parts else ''

        if sign_type not in ('park', 'park_Yasak'):
            return

        # Levha koordinatı var mı?
        if len(parts) >= 3:
            try:
                sx = float(parts[1])
                sy = float(parts[2])
            except ValueError:
                sx, sy = self.vehicle_x, self.vehicle_y
        else:
            # Koordinat yoksa araç pozisyonunu kullan
            sx, sy = self.vehicle_x, self.vehicle_y

        # OSM kırmızı noktalarına (slot köşelerine) olan mesafeyi hesapla
        # ve en yakın slotu bul
        best_slot, best_dist = self._closest_slot_by_corners(sx, sy)

        if best_dist < self.sign_thr:
            old = self.slot_sign[best_slot]
            self.slot_sign[best_slot] = sign_type
            self.get_logger().info(
                f'Levha eşleşti: {sign_type} -> {best_slot} '
                f'(mesafe={best_dist:.2f}m, önceki={old})'
            )
        else:
            self.get_logger().warn(
                f'Levha {sign_type} için uygun slot bulunamadı '
                f'(en yakın={best_slot}, mesafe={best_dist:.2f}m > eşik={self.sign_thr}m)'
            )

    # ── Yardımcı fonksiyonlar ─────────────────────────────────────────────────
    def _closest_slot(self, x: float, y: float) -> tuple[str, float]:
        """Merkeze göre en yakın slotu döner."""
        best_slot = None
        best_dist = float('inf')
        for slot_name, slot in self.park_slots.items():
            cx, cy = slot['center']
            d = math.hypot(x - cx, y - cy)
            if d < best_dist:
                best_dist = d
                best_slot = slot_name
        return best_slot, best_dist

    def _closest_slot_by_corners(self, x: float, y: float) -> tuple[str, float]:
        """
        Her slotun köşe noktalarına olan minimum mesafeyi hesaplar.
        OSM'deki kırmızı noktalar (slot köşeleri) ile levha konumu arasındaki
        mesafeyi kullanarak eşleştirme yapar.
        """
        best_slot = None
        best_dist = float('inf')
        for slot_name, slot in self.park_slots.items():
            for (cx, cy) in slot['corners']:
                d = math.hypot(x - cx, y - cy)
                if d < best_dist:
                    best_dist = d
                    best_slot = slot_name
        return best_slot, best_dist

    # ── Publish ───────────────────────────────────────────────────────────────
    def _publish_status(self):
        """
        Her slot için karar ver ve publish et.
        
        Karar mantığı:
          engel=True  OR  sign='park_Yasak'  ->  park_yapilmaz
          engel=False AND sign='park'        ->  park_yapilir
          engel=False AND sign=None          ->  bilinmiyor (yine de publish et)
        """
        lines = []
        for slot_name in sorted(self.park_slots.keys(),
                                key=lambda s: self.park_slots[s]['slot_num']):
            num = self.park_slots[slot_name]['slot_num']
            has_obstacle = self.slot_obstacle[slot_name]
            sign = self.slot_sign[slot_name]

            if has_obstacle or sign == 'park_Yasak':
                status = 'park yapılamaz'
            elif sign == 'park':
                status = 'park yapılabilir'
            else:
                # Henüz levha eşleşmedi, engel de yok
                status = 'durum bilinmiyor'

            reason_parts = []
            if has_obstacle:
                reason_parts.append('engel')
            if sign == 'park_Yasak':
                reason_parts.append('park_Yasak levhası')
            elif sign == 'park':
                reason_parts.append('park levhası')

            reason = f' [{", ".join(reason_parts)}]' if reason_parts else ''
            line = f'Slot {num} {status}{reason}'
            lines.append(line)

        output = ' | '.join(lines)
        msg = String()
        msg.data = output
        self.pub_park_line.publish(msg)

        # Ayrıca her slotu ayrı ayrı da publish etmek istersen:
        for line in lines:
            individual = String()
            individual.data = line
            self.pub_park_line.publish(individual)

        self.get_logger().debug(f'Publish: {output}')

        # Özet log (sadece değişen slotlar için)
        blocked = [s for s in self.park_slots if self.slot_obstacle[s] or
                   self.slot_sign[s] == 'park_Yasak']
        free = [s for s in self.park_slots if not self.slot_obstacle[s] and
                self.slot_sign[s] == 'park']
        if blocked or free:
            self.get_logger().info(
                f'Dolu: {sorted(blocked)} | Boş: {sorted(free)}'
            )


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
