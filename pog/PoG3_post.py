#SabM
#PoG3_post: after-session products for a PoG3 session
'''
RUN:   python PoG3_post.py sessions/<participant>_<date_time>
       (from the pog/ folder; needs:  pip install openpyxl)

READS the session's frames.csv, events.csv, session.json and the pages in pages/.
MAKES, in results/<session name>/ (next to this script; sessions/ keeps the raw recordings):
  sessionMap_<page>.png   copy of the page with the gaze TRAIL: path shading light -> dark
                          over time, a dot at each stop sized by how long it lasted,
                          numbers on the first stops, zones tinted by share of dwell
  sessionReport.xlsx      one TAB PER PAGE:
                            top    page overview (time on page, off page, valid data,
                                   blinks, look-aways by direction, pauses, time on NEXT)
                            below  scan path: every visit in order, with start time,
                                   duration, previous and next place looked

RULES (kept simple and stated in the workbook):
  - a visit counts only if gaze stays in one place for >= 0.1 s (removes border jitter)
  - "places" are zone numbers, NEXT, off_page:<left/right/up/down>, or no_face
  - zone 0 (gaze on a zone line) is treated as in-between and skipped
'''
import csv
import json
import os
import sys

import cv2
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

import zone_maps

MIN_VISIT_S = 0.1          #shorter stays are jitter, not visits
MAX_FRAME_GAP_S = 0.2      #a frame never counts for more than this (covers dropped frames)
MAP_HEIGHT = 1200          #trail maps are drawn at this height so small pages stay readable
NUMBERED_STOPS = 15        #how many stops get an order number on the map


#---------------------------------------------------------------- loading
def readCsv(path):
    with open(path, newline="") as csvFile:
        return list(csv.DictReader(csvFile))


def toFloat(text):
    return float(text) if text not in ("", "None") else None


def loadSession(sessionFolder):
    frames = readCsv(os.path.join(sessionFolder, "frames.csv"))
    for row in frames:
        row["t"] = float(row["t"])
        for key in ("gaze_x", "gaze_y", "smooth_x", "smooth_y"):
            row[key] = toFloat(row[key])
    events = readCsv(os.path.join(sessionFolder, "events.csv"))
    for row in events:
        row["t"] = float(row["t"])
    with open(os.path.join(sessionFolder, "session.json")) as infoFile:
        info = json.load(infoFile)
    return frames, events, info


#---------------------------------------------------------------- per-frame "place"
def offPageDirection(row, pageW, pageH):
    '''Which page edge the gaze went past (from the smoothed point).'''
    x, y = row["smooth_x"], row["smooth_y"]
    if x is None:
        return "off_page"
    sides = []
    if y < 0: sides.append("up")
    if y >= pageH: sides.append("down")
    if x < 0: sides.append("left")
    if x >= pageW: sides.append("right")
    return "off_page:" + "-".join(sides) if sides else "off_page"


def placeOf(row, pageW, pageH):
    '''What one frame counts as: a zone, NEXT, an off-page direction, no_face, or None (skip).'''
    if row["reason"] == "ok":
        if row["zone"] == "next":
            return "NEXT"
        if row["zone"] in ("", "0"):
            return None                       #on a zone line: in-between
        return f"zone {row['zone']}"
    if row["reason"] == "off_page":
        return offPageDirection(row, pageW, pageH)
    if row["reason"] == "no_face":
        return "no_face"
    return None                               #blink / rejected / no_frame: not a place


def frameDurations(pageFrames):
    '''Each frame lasts until the next one (capped), the last one a typical frame.'''
    times = [row["t"] for row in pageFrames]
    gaps = [min(b - a, MAX_FRAME_GAP_S) for a, b in zip(times, times[1:])]
    typical = float(np.median(gaps)) if gaps else 1 / 30
    return gaps + [typical]


#---------------------------------------------------------------- visits (scan path)
def buildVisits(pageFrames, durations, pageW, pageH, pageStart):
    '''Group consecutive frames with the same place into visits; drop short ones; merge neighbours.'''
    runs = []
    for row, duration in zip(pageFrames, durations):
        place = placeOf(row, pageW, pageH)
        if place is None:
            continue
        if runs and runs[-1]["place"] == place:
            runs[-1]["duration"] += duration
            runs[-1]["frames"].append(row)
        else:
            runs.append({"place": place, "start": row["t"], "duration": duration, "frames": [row]})

    kept = [run for run in runs if run["duration"] >= MIN_VISIT_S]
    merged = []
    for run in kept:                          #two visits to the same place with only jitter between = one visit
        if merged and merged[-1]["place"] == run["place"]:
            merged[-1]["duration"] = run["start"] + run["duration"] - merged[-1]["start"]
            merged[-1]["frames"] += run["frames"]
        else:
            merged.append(run)

    for index, visit in enumerate(merged):
        visit["start_s"] = round(visit["start"] - pageStart, 2)
        visit["duration_s"] = round(visit["duration"], 2)
        visit["previous"] = merged[index - 1]["place"] if index > 0 else "(page start)"
        visit["next"] = merged[index + 1]["place"] if index + 1 < len(merged) else "(page end)"
        points = [(r["smooth_x"], r["smooth_y"]) for r in visit["frames"] if r["smooth_x"] is not None]
        visit["center"] = tuple(np.mean(points, axis=0)) if points else None
    return merged


#---------------------------------------------------------------- page overview
def countRuns(pageFrames, reason):
    '''How many separate stretches of frames have this reason.'''
    count, inside = 0, False
    for row in pageFrames:
        if row["reason"] == reason and not inside:
            count += 1
        inside = row["reason"] == reason
    return count


def pageOverview(pageName, pageFrames, durations, visits, events, pageStart, pageEnd):
    total = sum(durations) or 1e-9
    timeWith = lambda reasons: sum(d for r, d in zip(pageFrames, durations) if r["reason"] in reasons)
    lookAways = [v for v in visits if v["place"].startswith("off_page") or v["place"] == "no_face"]
    direction = lambda word: sum(1 for v in lookAways if word in v["place"])

    pauseStarts = [e for e in events if e["page"] == pageName and e["event"] == "pause_start"]
    pauseEnds = [e for e in events if e["page"] == pageName and e["event"] == "pause_end"]
    pausedSeconds = 0.0
    for start in pauseStarts:
        laterEnds = [end["t"] for end in pauseEnds if end["t"] >= start["t"]]
        pausedSeconds += (laterEnds[0] if laterEnds else pageEnd) - start["t"]

    return [
        ("Page time (s)", round(pageEnd - pageStart, 2), "page shown -> NEXT clicked"),
        ("On page (s)", round(timeWith({"ok"}), 2), "valid gaze on the page or NEXT"),
        ("Off page (s)", round(timeWith({"off_page", "no_face"}), 2), "valid gaze off the page, or no face"),
        ("Valid data (%)", round(100 * timeWith({"ok", "off_page"}) / total, 1),
         "share of time with a usable gaze point"),
        ("Blinks", countRuns(pageFrames, "blink"), "separate stretches of closed eyes"),
        ("Look-aways", len(lookAways), "off-page or no-face visits >= 0.1 s"),
        ("   left", direction("left"), "gaze past the page's left edge"),
        ("   right", direction("right"), ""),
        ("   up", direction("up"), ""),
        ("   down", direction("down"), ""),
        ("   no face", direction("no_face"), "turned away / left the camera"),
        ("Pauses", len(pauseStarts), "page blurred after 1.5 s away"),
        ("Paused (s)", round(pausedSeconds, 2), ""),
        ("Time on NEXT (s)", round(sum(v["duration_s"] for v in visits if v["place"] == "NEXT"), 2),
         "looking at NEXT before moving on"),
    ]


#---------------------------------------------------------------- trail map
def drawTrailMap(page, visits, pageFrames, outputPath):
    pageImage, labelImage, zoneList = page["image"], page["labels"], page["zones"]
    pageH, pageW = pageImage.shape[:2]
    scale = MAP_HEIGHT / pageH
    canvas = cv2.resize(pageImage, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    #zones tinted by share of dwell (warmer = more)
    zoneDwell = {}
    for visit in visits:
        if visit["place"].startswith("zone "):
            zoneNumber = int(visit["place"].split()[1])
            zoneDwell[zoneNumber] = zoneDwell.get(zoneNumber, 0) + visit["duration_s"]
    if zoneDwell:
        mostDwell = max(zoneDwell.values())
        bigLabels = cv2.resize(labelImage.astype(np.float32), (canvas.shape[1], canvas.shape[0]),
                               interpolation=cv2.INTER_NEAREST).astype(np.int32)
        for zoneNumber, seconds in zoneDwell.items():
            share = seconds / mostDwell
            inZone = bigLabels == zoneNumber
            tint = np.array([60, 140 + 100 * (1 - share), 255], np.float32)   #orange -> red as share grows
            canvas[inZone] = (canvas[inZone] * (1 - 0.35 * share) + tint * 0.35 * share).astype(np.uint8)

    #trail: smoothed path on the page, light -> dark over time, broken at gaps
    trailPoints = [(r["t"], r["smooth_x"], r["smooth_y"]) for r in pageFrames
                   if r["reason"] == "ok" and r["smooth_x"] is not None and r["zone"] != "next"]
    if len(trailPoints) > 1:
        startT, endT = trailPoints[0][0], trailPoints[-1][0]
        span = max(endT - startT, 1e-9)
        for (t0, x0, y0), (t1, x1, y1) in zip(trailPoints, trailPoints[1:]):
            if t1 - t0 > 0.3:                 #gap (blink, look-away): don't connect
                continue
            progress = (t1 - startT) / span
            shade = int(200 - 170 * progress)
            color = (255, shade, shade // 3)  #light blue -> deep blue
            cv2.line(canvas, (int(x0 * scale), int(y0 * scale)), (int(x1 * scale), int(y1 * scale)),
                     color, 2, cv2.LINE_AA)

    #stops: one dot per on-page visit, sized by duration, first ones numbered
    stopNumber = 0
    for visit in visits:
        if not visit["place"].startswith("zone ") or visit["center"] is None:
            continue
        stopNumber += 1
        cx, cy = int(visit["center"][0] * scale), int(visit["center"][1] * scale)
        radius = int(6 + 10 * min(visit["duration_s"], 3.0))
        cv2.circle(canvas, (cx, cy), radius, (40, 40, 200), 2, cv2.LINE_AA)
        if stopNumber <= NUMBERED_STOPS:              #white badge so the number reads over the trail
            label = str(stopNumber)
            (textW, textH), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            badgeX, badgeY = cx + radius - 4, cy - radius + 4    #badge sits on the dot's upper right
            cv2.circle(canvas, (badgeX, badgeY), 11, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (badgeX, badgeY), 11, (40, 40, 200), 1, cv2.LINE_AA)
            cv2.putText(canvas, label, (badgeX - textW // 2, badgeY + textH // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(outputPath, canvas)


#---------------------------------------------------------------- workbook
def writePageTab(workbook, pageName, overview, visits):
    sheet = workbook.create_sheet(title=os.path.splitext(pageName)[0][:31])
    bold, plain, note = Font(name="Arial", bold=True), Font(name="Arial"), Font(name="Arial", italic=True, color="666666")
    headerFill = PatternFill("solid", start_color="DDE6F0")

    sheet["A1"] = f"Page: {pageName}"
    sheet["A1"].font = Font(name="Arial", bold=True, size=13)
    sheet["A3"], sheet["B3"], sheet["C3"] = "Overview", "Value", "Meaning"
    for cell in ("A3", "B3", "C3"):
        sheet[cell].font, sheet[cell].fill = bold, headerFill
    for rowIndex, (label, value, meaning) in enumerate(overview, start=4):
        sheet.cell(rowIndex, 1, label).font = plain
        sheet.cell(rowIndex, 2, value).font = plain
        sheet.cell(rowIndex, 3, meaning).font = note

    pathTop = 4 + len(overview) + 2
    sheet.cell(pathTop, 1, "Scan path").font = Font(name="Arial", bold=True, size=12)
    headers = ["#", "Looked at", "Start (s)", "Duration (s)", "Came from", "Went to"]
    for column, header in enumerate(headers, start=1):
        cell = sheet.cell(pathTop + 1, column, header)
        cell.font, cell.fill = bold, headerFill
    firstRow = pathTop + 2
    for index, visit in enumerate(visits, start=1):
        rowValues = [index, visit["place"], visit["start_s"], visit["duration_s"], visit["previous"], visit["next"]]
        for column, value in enumerate(rowValues, start=1):
            sheet.cell(firstRow + index - 1, column, value).font = plain
    lastRow = firstRow + max(len(visits), 1) - 1

    totalsRow = lastRow + 2                   #totals as formulas so they follow the table
    sheet.cell(totalsRow, 1, "Visits").font = bold
    sheet.cell(totalsRow, 2, f"=COUNT(A{firstRow}:A{lastRow})").font = plain
    sheet.cell(totalsRow + 1, 1, "Time in visits (s)").font = bold
    sheet.cell(totalsRow + 1, 2, f"=SUM(D{firstRow}:D{lastRow})").font = plain
    sheet.cell(totalsRow + 1, 2).number_format = "0.00"
    sheet.cell(totalsRow + 3, 1, f"A visit counts only if gaze stays >= {MIN_VISIT_S} s in one place; "
                                 "zone lines (zone 0) are skipped as in-between.").font = note

    for column, width in zip("ABCDEF", (22, 16, 38, 13, 18, 18)):
        sheet.column_dimensions[column].width = width
    sheet.freeze_panes = sheet.cell(firstRow, 1)
    for row in sheet.iter_rows():
        for cell in row:
            cell.alignment = Alignment(vertical="center")


#---------------------------------------------------------------- main
def main(sessionFolder):
    frames, events, info = loadSession(sessionFolder)
    scriptFolder = os.path.dirname(os.path.abspath(__file__))
    pagesFolder = os.path.join(scriptFolder, "pages")

    sessionName = os.path.basename(os.path.normpath(sessionFolder))
    resultsFolder = os.path.join(scriptFolder, "results", sessionName)
    os.makedirs(resultsFolder, exist_ok=True)

    workbook = Workbook()
    workbook.remove(workbook.active)
    for pageInfo in info["pages"]:
        pageName = pageInfo["name"]
        shown = [e["t"] for e in events if e["page"] == pageName and e["event"] == "page_shown"]
        if not shown:
            continue                          #session ended before this page appeared
        pageStart = shown[0]
        nexts = [e["t"] for e in events if e["page"] == pageName and e["event"] == "next_clicked"]
        pageFrames = [row for row in frames if row["page"] == pageName]
        pageEnd = nexts[0] if nexts else (pageFrames[-1]["t"] if pageFrames else pageStart)
        if not pageFrames:
            continue

        pagePath = os.path.join(pagesFolder, pageName)
        mapPath = pagePath[:-4] + "zoning.png"
        pageImage, labelImage, zoneList = zone_maps.load_zone_map(pagePath, mapPath)
        page = {"image": pageImage, "labels": labelImage, "zones": zoneList}
        pageH, pageW = pageImage.shape[:2]

        durations = frameDurations(pageFrames)
        visits = buildVisits(pageFrames, durations, pageW, pageH, pageStart)
        overview = pageOverview(pageName, pageFrames, durations, visits, events, pageStart, pageEnd)

        drawTrailMap(page, visits, pageFrames,
                     os.path.join(resultsFolder, f"sessionMap_{os.path.splitext(pageName)[0]}.png"))
        writePageTab(workbook, pageName, overview, visits)

    reportPath = os.path.join(resultsFolder, "sessionReport.xlsx")
    workbook.save(reportPath)
    print(f"saved -> {resultsFolder}  (sessionReport.xlsx + sessionMap images)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python PoG3_post.py sessions/<participant>_<date_time>")
    main(sys.argv[1])
