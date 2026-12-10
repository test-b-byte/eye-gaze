#SabM
#PoG3: experiment session runner (PoG2 gaze tracking + pages, zones, pause, Next button, data package)
'''
WHAT A SESSION DOES:
  1. Asks for a participant ID in the terminal.
  2. Loads every page in pages/ (doc1.png, doc2.png, ...) in filename order, each with its
     zoning map (doc1zoning.png) turned into zones by zone_maps.py.
  3. Shows one page full screen with a NEXT button in the margin. Clicking it (or pressing n)
     moves to the next page; after the last page the session ends and the data is saved.
  4. Every camera frame: PoG2's gaze chain -> screen point -> page point -> zone.
     Each frame gets a VALIDITY REASON:
        ok        valid gaze on the page (or on the Next button)
        off_page  valid gaze, but outside the page
        no_face   camera can't find a face
        blink     eyes closed
        rejected  face found but landmarks failed the plausibility check (tracker error)
  5. PAUSE: off_page or no_face for 1.5 s straight -> page blurs and freezes.
     Gaze back on the page for 0.3 s -> resumes. Blinks and tracker errors never trigger it.
  6. Saves ONLY gaze data (no video, no face images, no landmarks):
        sessions/<participant>_<date_time>/frames.csv   one row per camera frame
        sessions/<participant>_<date_time>/events.csv   page shown, next, pause start/end, end
        sessions/<participant>_<date_time>/session.json settings, pages, timings

WINDOWS: "session"   = what the participant sees (page + NEXT only, full screen)
         "evaluator" = the twin: zones tinted, current zone outlined, gaze ripple, status.
                       Drag it to a second monitor; on one screen, press f to un-fullscreen
                       the session window so both are visible (gaze accuracy assumes full screen).

KEYS:  n = next page (same as the button)    f = session window full screen on/off
       r = tracker reset                     q = quit early (data is still saved)
'''
import csv
import glob
import json
import math
import os
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import zone_maps


#================================================================ session settings
pagesFolder = "pages"
sessionsFolder = "sessions"
pauseAfterSeconds = 1.5      #off page / no face this long -> pause
resumeAfterSeconds = 0.3     #back on the page this long -> resume
blinkRatio = 0.12            #lid gap / eye width below this (both eyes) = blink


#================================================================ face model (from PoG2)
modelLocation = python.BaseOptions(model_asset_path='face_landmarker.task')
landmarkerSettings = vision.FaceLandmarkerOptions(
    base_options=modelLocation,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.6,
    min_face_presence_confidence=0.6,
    min_tracking_confidence=0.6
)
faceFinder = vision.FaceLandmarker.create_from_options(landmarkerSettings)


#================================================================ camera + screen (from PoG2)
vid = cv2.VideoCapture(0)
camWidth = int(vid.get(cv2.CAP_PROP_FRAME_WIDTH))
assumedFOV = 60.0
focalLengthPx = (camWidth / 2) / math.tan(math.radians(assumedFOV / 2))

screenWidthMM = 302.0
screenPxW = 1512
screenPxH = 982
PixelXMM = screenPxW / screenWidthMM
cameraAboveMM = 8.0

StandardIris = 11.7
pupilSpacingMM = 63.0
noseDepthRatio = 2.5
vertGain = 1.0

#"level" head tilt: slow drift correction
neutralPitchRat = None
levelTimeConstant = 45.0
warmupSeconds = 10.0
warmupTimeConstant = 3.0
warmupStart = time.time()
lastFrameTime = time.time()

#jitter control
recentGaze = deque(maxlen=15)
smoothX = None
smoothY = None
smoothAlpha = 0.07
deadZonePx = 30

#misfit rejection
lastPupilMid = None
rejectStreak = 0

rippleStart = time.time()


#================================================================ helper functions (from PoG2)
def rippleGaze(canvas, xCord, yCord, rippleStart, rippleColor=(255, 60, 0)):
    ringGap = .3
    ringLife = .5
    cycle = ringGap * 3
    phase = (time.time() - rippleStart) % cycle
    for n in range(3):
        ringAge = phase - n * ringGap
        if ringAge < 0:
            ringAge += cycle
        if ringAge < ringLife:
            progress = ringAge / ringLife
            fade = math.sin(math.pi * progress)
            ringRadius = int(4 + n * 4 + progress * 3)
            ringLayer = canvas.copy()
            cv2.circle(ringLayer, (xCord, yCord), ringRadius, rippleColor, 2)
            cv2.addWeighted(ringLayer, fade, canvas, 1 - fade, 0, canvas)


def eyeAngle(shiftMM):
    sineValue = max(-1.0, min(1.0, shiftMM / 11.0))
    return math.degrees(math.asin(sineValue))


def plausibleFace(face, frameW, frameH):
    global lastPupilMid, rejectStreak
    point = lambda i: (face[i].x * frameW, face[i].y * frameH)
    for outer, inner, top, bottom, iris in ((33, 133, 159, 145, 468), (263, 362, 386, 374, 473)):
        irisX, irisY = point(iris)
        leftX, rightX = sorted([point(outer)[0], point(inner)[0]])
        margin = 0.3 * (rightX - leftX)
        if not (leftX <= irisX <= rightX):
            rejectStreak += 1
            return False
        if not (point(top)[1] - margin <= irisY <= point(bottom)[1] + margin):
            rejectStreak += 1
            return False
    if point(1)[1] <= max(point(33)[1], point(263)[1]):
        rejectStreak += 1
        return False
    pupilA, pupilB = point(468), point(473)
    pupilMid = ((pupilA[0] + pupilB[0]) / 2, (pupilA[1] + pupilB[1]) / 2)
    eyeSpacing = math.dist(pupilA, pupilB)
    if lastPupilMid is not None and rejectStreak < 10:
        if math.dist(pupilMid, lastPupilMid) > 0.5 * eyeSpacing:
            rejectStreak += 1
            return False
    lastPupilMid = pupilMid
    rejectStreak = 0
    return True


def trackGaze(frame):
    '''PoG2's gaze chain for one frame. Returns (reason, rawX, rawY) in SCREEN pixels;
    rawX/rawY are None unless reason is "gaze". Updates smoothX/smoothY.'''
    global neutralPitchRat, lastFrameTime, smoothX, smoothY

    colorFix = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frameH, frameW = frame.shape[:2]
    mediapipeFrame = mp.Image(image_format=mp.ImageFormat.SRGB, data=colorFix)
    timestampMs = int((time.time() - rippleStart) * 1000)
    faceResult = faceFinder.detect_for_video(mediapipeFrame, timestampMs)

    if len(faceResult.face_landmarks) == 0:
        return "no_face", None, None
    if not plausibleFace(faceResult.face_landmarks[0], frameW, frameH):
        return "rejected", None, None

    faceMain = faceResult.face_landmarks[0]
    irisA = faceMain[468:473]
    irisB = faceMain[473:478]
    eyeA = [faceMain[33], faceMain[133], faceMain[159], faceMain[145]]
    eyeB = [faceMain[263], faceMain[362], faceMain[386], faceMain[374]]
    noseTip = faceMain[1]
    px = lambda landmark: (landmark.x * frameW, landmark.y * frameH)

    eyeWidthA = math.dist(px(eyeA[0]), px(eyeA[1]))
    eyeWidthB = math.dist(px(eyeB[0]), px(eyeB[1]))

    #blink: both lid gaps tiny compared with eye width
    lidRatioA = math.dist(px(eyeA[2]), px(eyeA[3])) / eyeWidthA
    lidRatioB = math.dist(px(eyeB[2]), px(eyeB[3])) / eyeWidthB
    if lidRatioA < blinkRatio and lidRatioB < blinkRatio:
        return "blink", None, None

    nudgeA = 0.12 * eyeWidthA
    nudgeB = 0.12 * eyeWidthB

    pupilDis = math.dist(px(irisA[0]), px(irisB[0]))
    distanceMilm = focalLengthPx * pupilSpacingMM / pupilDis

    irisWpixelA = math.dist(px(irisA[1]), px(irisA[3]))
    irisWpixelB = math.dist(px(irisB[1]), px(irisB[3]))

    rearSightPostX = (eyeA[0].x + eyeB[0].x) / 2
    rearSightPostY = (eyeA[0].y + eyeB[0].y) / 2
    eyeDistancex = abs(eyeA[0].x - eyeB[0].x)
    headRotRat = (noseTip.x - rearSightPostX) / eyeDistancex
    headPitchRat = (noseTip.y - rearSightPostY) / eyeDistancex

    #X
    eyeCenterR = (eyeA[0].x + eyeA[1].x) / 2 * frameW
    eyeCenterL = (eyeB[0].x + eyeB[1].x) / 2 * frameW
    shiftA_mm = (irisA[0].x * frameW - eyeCenterR) * StandardIris / irisWpixelA
    shiftB_mm = (irisB[0].x * frameW - eyeCenterL) * StandardIris / irisWpixelB
    eYaw = (eyeAngle(shiftA_mm) + eyeAngle(shiftB_mm)) / 2
    headYaw = math.degrees(math.atan(headRotRat * noseDepthRatio))
    gazeXmm = -distanceMilm * math.tan(math.radians(eYaw + headYaw))
    gazeScreenX = screenPxW / 2 + gazeXmm * PixelXMM

    #Y
    eyeCenterRY = (eyeA[0].y * frameH + (eyeA[1].y * frameH - nudgeA)) / 2
    eyeCenterLY = (eyeB[0].y * frameH + (eyeB[1].y * frameH - nudgeB)) / 2
    shiftAY_mm = (irisA[0].y * frameH - eyeCenterRY) * StandardIris / irisWpixelA
    shiftBY_mm = (irisB[0].y * frameH - eyeCenterLY) * StandardIris / irisWpixelB
    ePitch = vertGain * (eyeAngle(shiftAY_mm) + eyeAngle(shiftBY_mm)) / 2

    now = time.time()
    frameGap = min(now - lastFrameTime, 0.1)
    lastFrameTime = now
    if neutralPitchRat is None:
        neutralPitchRat = headPitchRat
    inWarmup = (now - warmupStart) < warmupSeconds
    nearCenter = (smoothX is not None
                  and abs(smoothX - screenPxW / 2) < 0.25 * screenPxW
                  and abs(smoothY - screenPxH / 2) < 0.25 * screenPxH)
    if inWarmup or nearCenter:
        timeConstant = warmupTimeConstant if inWarmup else levelTimeConstant
        neutralPitchRat += (1 - math.exp(-frameGap / timeConstant)) * (headPitchRat - neutralPitchRat)
    headPitch = math.degrees(math.atan((headPitchRat - neutralPitchRat) * noseDepthRatio))
    gazeYmm = distanceMilm * math.tan(math.radians(ePitch + headPitch))
    gazeScreenY = (gazeYmm - cameraAboveMM) * PixelXMM

    #jitter control
    recentGaze.append((gazeScreenX, gazeScreenY))
    medianX = float(np.median([gazePoint[0] for gazePoint in recentGaze]))
    medianY = float(np.median([gazePoint[1] for gazePoint in recentGaze]))
    if smoothX is None:
        smoothX, smoothY = medianX, medianY
    elif math.dist((medianX, medianY), (smoothX, smoothY)) > deadZonePx:
        smoothX += smoothAlpha * (medianX - smoothX)
        smoothY += smoothAlpha * (medianY - smoothY)

    return "gaze", gazeScreenX, gazeScreenY


def resetTracker():
    global neutralPitchRat, warmupStart, smoothX, smoothY, lastPupilMid, rejectStreak
    neutralPitchRat = None
    warmupStart = time.time()
    recentGaze.clear()
    smoothX = smoothY = None
    lastPupilMid = None
    rejectStreak = 0


#================================================================ pages + layout
def loadPages():
    '''Every page image in pages/ (skipping the zoning maps), with its zones.'''
    pagePaths = sorted(p for p in glob.glob(os.path.join(pagesFolder, "*.png"))
                       if not p.endswith("zoning.png"))
    pages = []
    for pagePath in pagePaths:
        mapPath = pagePath[:-4] + "zoning.png"
        if os.path.exists(mapPath):
            pageImage, labelImage, zoneList = zone_maps.load_zone_map(pagePath, mapPath)
        else:
            pageImage = cv2.imread(pagePath)
            labelImage, zoneList = np.zeros(pageImage.shape[:2], np.int32), []
        pages.append({"name": os.path.basename(pagePath), "image": pageImage,
                      "labels": labelImage, "zones": zoneList,
                      "zonePreview": zone_maps.draw_preview(pageImage, labelImage, zoneList)})
    return pages


nextButton = (screenPxW - 220, screenPxH - 110, screenPxW - 40, screenPxH - 40)   #x1, y1, x2, y2


def pageLayout(pageImage):
    '''Scale the page to fit the screen height, centered. Returns (scale, offsetX, offsetY).'''
    pageH, pageW = pageImage.shape[:2]
    scale = min((screenPxH - 40) / pageH, (screenPxW - 480) / pageW)
    offsetX = int((screenPxW - pageW * scale) / 2)
    offsetY = int((screenPxH - pageH * scale) / 2)
    return scale, offsetX, offsetY


def drawPageCanvas(pageImage, layout, buttonEnabled=True):
    scale, offsetX, offsetY = layout
    canvas = np.full((screenPxH, screenPxW, 3), 255, np.uint8)
    drawn = cv2.resize(pageImage, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    canvas[offsetY:offsetY + drawn.shape[0], offsetX:offsetX + drawn.shape[1]] = drawn
    x1, y1, x2, y2 = nextButton
    buttonColor = (80, 160, 60) if buttonEnabled else (190, 190, 190)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), buttonColor, -1)
    cv2.putText(canvas, "NEXT", (x1 + 42, y1 + 47), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    return canvas


def screenToPage(screenX, screenY, layout):
    scale, offsetX, offsetY = layout
    return (screenX - offsetX) / scale, (screenY - offsetY) / scale


def onNextButton(screenX, screenY):
    x1, y1, x2, y2 = nextButton
    return x1 <= screenX <= x2 and y1 <= screenY <= y2


#================================================================ mouse: clicking NEXT
nextRequested = False


def onMouse(event, mouseX, mouseY, flags, userData):
    global nextRequested
    if event == cv2.EVENT_LBUTTONDOWN and onNextButton(mouseX, mouseY):
        nextRequested = True


#================================================================ session
def runSession():
    global nextRequested
    participant = input("participant ID: ").strip() or "anon"
    pages = loadPages()
    if not pages:
        raise SystemExit(f"no pages found in {pagesFolder}/")

    sessionStart = time.time()
    sessionName = f"{participant}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    frameRows, eventRows = [], []
    clock = lambda: round(time.time() - sessionStart, 3)       #seconds since session start
    logEvent = lambda pageName, event, detail="": eventRows.append([clock(), pageName, event, detail])

    cv2.namedWindow("session", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("session", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setMouseCallback("session", onMouse)
    cv2.namedWindow("evaluator", cv2.WINDOW_NORMAL)          #separate twin window
    cv2.resizeWindow("evaluator", screenPxW // 2, screenPxH // 2)
    fullScreen = True

    pageIndex = 0
    layout = pageLayout(pages[0]["image"])
    logEvent(pages[0]["name"], "page_shown")
    paused = False
    awaySince = None             #when the current off-page / no-face stretch began
    backSince = None             #when gaze came back onto the page (while paused)
    aborted = False
    keepRunning = True

    while keepRunning:
        page = pages[pageIndex]
        gotFrame, frame = vid.read()
        reason, rawX, rawY = ("no_frame", None, None) if not gotFrame else trackGaze(frame)

        #---- where is the gaze: page point, zone, validity reason ----
        pageX = pageY = smoothPageX = smoothPageY = None
        zone = ""
        if reason == "gaze":
            pageX, pageY = screenToPage(rawX, rawY, layout)
            smoothPageX, smoothPageY = screenToPage(smoothX, smoothY, layout)
            pageH, pageW = page["image"].shape[:2]
            if onNextButton(smoothX, smoothY):
                reason, zone = "ok", "next"
            elif 0 <= smoothPageX < pageW and 0 <= smoothPageY < pageH:
                reason = "ok"
                zone = zone_maps.zone_at(page["labels"], smoothPageX, smoothPageY)   #0 = on a line / unzoned
            else:
                reason = "off_page"

        #---- pause rule ----
        now = time.time()
        if reason in ("off_page", "no_face"):
            backSince = None
            awaySince = awaySince or now
            if not paused and now - awaySince >= pauseAfterSeconds:
                paused = True
                logEvent(page["name"], "pause_start", reason)
        elif reason == "ok":
            awaySince = None
            if paused:
                backSince = backSince or now
                if now - backSince >= resumeAfterSeconds:
                    paused = False
                    backSince = None
                    logEvent(page["name"], "pause_end")
        #blink / rejected / no_frame: hold the timers as they are

        frameRows.append([clock(), page["name"], reason,
                          None if pageX is None else round(pageX, 1),
                          None if pageY is None else round(pageY, 1),
                          None if smoothPageX is None else round(smoothPageX, 1),
                          None if smoothPageY is None else round(smoothPageY, 1),
                          zone, int(paused)])

        #---- draw: participant window (page + NEXT only) ----
        canvas = drawPageCanvas(page["image"], layout, buttonEnabled=not paused)
        if paused:
            canvas = cv2.GaussianBlur(canvas, (0, 0), 15)
            cv2.putText(canvas, "Look back at the page to continue", (screenPxW // 2 - 330, screenPxH // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (40, 40, 40), 3)
        cv2.imshow("session", canvas)

        #---- draw: evaluator twin (never blurred, always shows gaze) ----
        twin = drawPageCanvas(page["zonePreview"], layout, buttonEnabled=not paused)
        if isinstance(zone, int) and zone > 0:                  #outline the zone being looked at
            scale, offsetX, offsetY = layout
            outline = np.array(page["zones"][zone - 1]["outline"], np.float32) * scale + (offsetX, offsetY)
            cv2.polylines(twin, [outline.astype(np.int32)], True, (0, 220, 255), 4)
        elif zone == "next":
            x1, y1, x2, y2 = nextButton
            cv2.rectangle(twin, (x1, y1), (x2, y2), (0, 220, 255), 4)
        if smoothX is not None:
            rippleGaze(twin, int(smoothX), int(smoothY), rippleStart)
        status = (f"{page['name']} {pageIndex + 1}/{len(pages)}   {clock():.1f}s   {reason}   "
                  f"zone {zone if zone != '' else '-'}")
        cv2.putText(twin, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 40), 2)
        if paused:
            cv2.putText(twin, "PAUSED", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 220), 3)
        cv2.imshow("evaluator", twin)

        #---- keys + next ----
        framekey = cv2.waitKey(1) & 0xFF
        if framekey == ord('n'):
            nextRequested = True
        elif framekey == ord('f'):
            fullScreen = not fullScreen
            cv2.setWindowProperty("session", cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullScreen else cv2.WINDOW_NORMAL)
        elif framekey == ord('r'):
            resetTracker()
        elif framekey == ord('q'):
            aborted = True

        if nextRequested and not paused:
            logEvent(page["name"], "next_clicked")
            pageIndex += 1
            if pageIndex < len(pages):
                layout = pageLayout(pages[pageIndex]["image"])
                logEvent(pages[pageIndex]["name"], "page_shown")
        nextRequested = False

        keepRunning = pageIndex < len(pages) and not aborted

    logEvent("", "session_end", "aborted" if aborted else "completed")
    vid.release()
    cv2.destroyAllWindows()

    #---- data package: gaze only ----
    sessionFolder = os.path.join(sessionsFolder, sessionName)
    os.makedirs(sessionFolder, exist_ok=True)
    with open(os.path.join(sessionFolder, "frames.csv"), "w", newline="") as frameFile:
        writer = csv.writer(frameFile)
        writer.writerow(["t", "page", "reason", "gaze_x", "gaze_y", "smooth_x", "smooth_y", "zone", "paused"])
        writer.writerows(frameRows)
    with open(os.path.join(sessionFolder, "events.csv"), "w", newline="") as eventFile:
        writer = csv.writer(eventFile)
        writer.writerow(["t", "page", "event", "detail"])
        writer.writerows(eventRows)
    with open(os.path.join(sessionFolder, "session.json"), "w") as infoFile:
        json.dump({
            "participant": participant,
            "started": datetime.fromtimestamp(sessionStart).isoformat(timespec="seconds"),
            "completed": not aborted,
            "pages": [{"name": p["name"], "size": list(p["image"].shape[:2]),
                       "zones": len(p["zones"])} for p in pages],
            "settings": {"pauseAfterSeconds": pauseAfterSeconds, "resumeAfterSeconds": resumeAfterSeconds,
                         "blinkRatio": blinkRatio, "assumedFOV": assumedFOV, "focalLengthPx": focalLengthPx,
                         "screenWidthMM": screenWidthMM, "screenPx": [screenPxW, screenPxH],
                         "smoothAlpha": smoothAlpha, "deadZonePx": deadZonePx,
                         "medianWindow": recentGaze.maxlen, "levelTimeConstant": levelTimeConstant},
            "coordinates": "gaze_x/gaze_y/smooth_x/smooth_y are in ORIGINAL page-image pixels",
        }, infoFile, indent=2)
    print(f"saved -> {sessionFolder}")

        #---- after-session products: trail maps + per-page report (results/<session>/) ----
    #the raw data is already saved above, so a problem here can never lose the session
    try:
        import PoG3_post
        PoG3_post.main(sessionFolder)
    except Exception as problem:
        print(f"post-processing didn't run ({problem}). The session is saved; run it by hand:\n"
              f"    python PoG3_post.py {sessionFolder}")


if __name__ == "__main__":
    runSession()