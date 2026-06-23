import csv
import json
import sys
import warnings

import pandas as pd
from kafka import KafkaConsumer, TopicPartition

# Wymuszenie kodowania UTF-8 dla konsoli Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

# Wyciszenie ostrzeżeń biblioteki kafka-python
warnings.filterwarnings("ignore", category=DeprecationWarning)

# CONFIG KAFKI
KAFKA_BOOTSTRAP_SERVERS = ['localhost:8081']
TOPICS = ['tomtom_traffic', 'port-traffic-events']
OUTPUT_CSV_FILE = 'traffic_ml_dataset.csv'

# Definicja kolumn w pliku CSV (Wektor cech dla ML)
CSV_COLUMNS = [
    'event_id', 'timestamp', 'city', 'source_type', 
    'road_name', 'lat', 'lon', 'status',
    'speed_kmh', 'is_bus_stop', 'delay_seconds', 
    'length_meters', 'magnitude'
]

def extract_features(msg_value):
    """Przekształca zagnieżdżony JSON z Kafki w płaski wiersz dla CSV."""
    location = msg_value.get('location', {}) or {}
    metrics = msg_value.get('metrics', {}) or {}
    
    return {
        'event_id': msg_value.get('event_id'),
        'timestamp': msg_value.get('timestamp'),
        'city': msg_value.get('city'),
        'source_type': msg_value.get('source_type'),
        'road_name': location.get('road_name'),
        'lat': location.get('lat'),
        'lon': location.get('lon'),
        'status': msg_value.get('status'),
        # Metryki ZTM
        'speed_kmh': metrics.get('speed_kmh'),
        'is_bus_stop': metrics.get('is_bus_stop'),
        # Metryki TomTom
        'delay_seconds': metrics.get('delay_seconds') or 0,
        'length_meters': metrics.get('length_meters') or 0,
        'magnitude': metrics.get('magnitude') or 0
    }

def drain_topic(consumer: KafkaConsumer, idle_timeout_ms: int = 10000):
    """Read until all assigned partitions reach end offset (not just first idle gap)."""
    end_offsets = consumer.end_offsets(consumer.assignment())

    while True:
        msg_pack = consumer.poll(timeout_ms=idle_timeout_ms)
        if not msg_pack:
            caught_up = all(
                consumer.position(tp) >= end_offsets[tp] for tp in consumer.assignment()
            )
            if caught_up:
                print("\n[+] Wszystkie partycje przeczytane do końca topicu.")
                break
            end_offsets = consumer.end_offsets(consumer.assignment())
            continue

        for messages in msg_pack.values():
            for message in messages:
                yield message


def print_export_summary(path: str) -> None:
    try:
        df = pd.read_csv(path, low_memory=False)
    except FileNotFoundError:
        return

    tt = df[df["source_type"] == "tomtom_traffic_api"].copy()
    if tt.empty:
        return

    ts = pd.to_datetime(tt["timestamp"], utc=True, format="mixed", errors="coerce")
    ts = ts.dropna()
    print("\n[+] Podsumowanie TomTom w CSV:")
    print(f"    rekordy: {len(tt)}")
    print(f"    zakres UTC: {ts.min()} -> {ts.max()}")
    print(f"    godziny UTC: {sorted(ts.dt.hour.unique().tolist())}")
    print("    (UTC+2 lokalnie PL: dodaj 2h, np. 16 UTC = 18:00)")


def main():
    print(f"[+] Inicjalizacja konsumenta (tryb archiwalny)...")
    
    # Tworzymy konsumenta czytającego od początku ('earliest')
    consumer = KafkaConsumer(
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        auto_offset_reset="earliest",
        enable_auto_commit=False,
        value_deserializer=lambda x: json.loads(x.decode("utf-8")),
    )

    partitions = []
    for topic in TOPICS:
        topic_parts = consumer.partitions_for_topic(topic)
        if topic_parts:
            partitions.extend(TopicPartition(topic, p) for p in sorted(topic_parts))
    consumer.assign(partitions)

    print(f"[+] Partycje do odczytu: {len(partitions)}")
    
    print(f"[+] Otwieranie pliku: {OUTPUT_CSV_FILE} do zapisu...")
    
    records_count = 0
    
    with open(OUTPUT_CSV_FILE, mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        
        print("[+] Pobieranie danych z Kafki. Proszę czekać...")
        
        for message in drain_topic(consumer):
            try:
                payload = message.value
                flat_row = extract_features(payload)
                writer.writerow(flat_row)
                
                records_count += 1
                if records_count % 5000 == 0:
                    print(f"[~] Zapisano już {records_count} wierszy...")
                    
            except Exception as e:
                print(f"[-] Błąd parsowania rekordu: {e}")
                        
    print(f"[+] SUKCES! Gotowy zbiór danych zapisano do: {OUTPUT_CSV_FILE}")
    print(f"[+] Łącznie wyeksportowano rekordów: {records_count}")
    print_export_summary(OUTPUT_CSV_FILE)

if __name__ == "__main__":
    main()