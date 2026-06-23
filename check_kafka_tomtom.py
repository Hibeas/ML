import json
import sys

from kafka import KafkaConsumer, TopicPartition

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

TOPIC = "tomtom_traffic"
BOOTSTRAP = ["localhost:8081"]


def main() -> None:
    consumer = KafkaConsumer(
        bootstrap_servers=BOOTSTRAP,
        auto_offset_reset="earliest",
        enable_auto_commit=False,
        consumer_timeout_ms=8000,
        value_deserializer=lambda x: json.loads(x.decode("utf-8")),
    )

    parts = consumer.partitions_for_topic(TOPIC)
    if not parts:
        print(f"[-] Brak topicu '{TOPIC}' albo Kafka niedostępna.")
        return

    tps = [TopicPartition(TOPIC, p) for p in sorted(parts)]
    end = consumer.end_offsets(tps)
    begin = consumer.beginning_offsets(tps)

    print(f"[+] Topic: {TOPIC}")
    for tp in tps:
        print(f"    partition {tp.partition}: offset {begin[tp]} -> {end[tp]} ({end[tp] - begin[tp]} msg)")

    consumer.assign(tps)
    for tp in tps:
        if end[tp] > begin[tp]:
            consumer.seek(tp, end[tp] - 1)
            for msg in consumer:
                ts = msg.value.get("timestamp")
                print(f"[+] Ostatnia wiadomość p{tp.partition}: {ts}")
                break

    consumer.assign(tps)
    for tp in tps:
        consumer.seek(tp, begin[tp])

    hours: set[int] = set()
    max_ts = None
    tomtom_count = 0
    total = 0

    for msg in consumer:
        total += 1
        value = msg.value
        if value.get("source_type") != "tomtom_traffic_api":
            continue
        tomtom_count += 1
        ts = value.get("timestamp")
        if not ts:
            continue
        if max_ts is None or ts > max_ts:
            max_ts = ts
        hours.add(int(ts[11:13]))

    print(f"[+] Przeskanowano wiadomości: {total}")
    print(f"[+] TomTom API w topicu: {tomtom_count}")
    print(f"[+] Max timestamp w Kafce: {max_ts}")
    print(f"[+] Godziny TomTom w Kafce (UTC): {sorted(hours)}")
    consumer.close()


if __name__ == "__main__":
    main()
