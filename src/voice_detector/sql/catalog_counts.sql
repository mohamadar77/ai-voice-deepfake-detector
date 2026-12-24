-- Counts over the manifest catalog (table "clips" in manifest.sqlite).
-- Every query is read-only and returns counts, never clip or speaker IDs.
-- exploration.run_catalog_queries splits this file on the "-- name:" lines.

-- name: partition_counts
-- Clips, speakers and label balance in each official partition.
SELECT
    official_split,
    COUNT(*) AS clips,
    COUNT(DISTINCT speaker_id) AS speakers,
    SUM(label = 'bonafide') AS bonafide,
    SUM(label = 'spoof') AS spoof,
    ROUND(1.0 * SUM(label = 'spoof') / NULLIF(SUM(label = 'bonafide'), 0), 3)
        AS spoof_per_bonafide
FROM clips
GROUP BY official_split
ORDER BY CASE official_split WHEN 'train' THEN 1 WHEN 'development' THEN 2 ELSE 3 END;

-- name: development_role_counts
-- The same for the select and threshold roles of the development partition.
SELECT
    development_role,
    COUNT(*) AS clips,
    COUNT(DISTINCT speaker_id) AS speakers,
    COUNT(DISTINCT CASE WHEN label = 'spoof' THEN speaker_id END) AS speakers_with_spoof,
    SUM(label = 'bonafide') AS bonafide,
    SUM(label = 'spoof') AS spoof,
    ROUND(1.0 * SUM(label = 'spoof') / NULLIF(SUM(label = 'bonafide'), 0), 3)
        AS spoof_per_bonafide
FROM clips
WHERE official_split = 'development'
GROUP BY development_role
ORDER BY development_role;

-- name: attack_counts
-- Spoof clips per attack in each partition.
SELECT official_split, attack_id, COUNT(*) AS clips
FROM clips
WHERE label = 'spoof'
GROUP BY official_split, attack_id
ORDER BY CASE official_split WHEN 'train' THEN 1 WHEN 'development' THEN 2 ELSE 3 END, attack_id;

-- name: audio_format_counts
-- Native sample rate and channel count in each partition.
SELECT official_split, sample_rate_hz, channels, COUNT(*) AS clips
FROM clips
GROUP BY official_split, sample_rate_hz, channels
ORDER BY CASE official_split WHEN 'train' THEN 1 WHEN 'development' THEN 2 ELSE 3 END, sample_rate_hz, channels;

-- name: repeated_checksums
-- Byte-identical files: checksums used more than once, and the clips involved.
SELECT COUNT(*) AS checksums, COALESCE(SUM(uses), 0) AS clips
FROM (
    SELECT COUNT(*) AS uses
    FROM clips
    GROUP BY checksum_sha256
    HAVING COUNT(*) > 1
);
