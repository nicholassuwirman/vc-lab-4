import cv2
import numpy as np

#--------------4.1 testing------------------
#cv2 fuer Image processing Funktionen
print("OpenCV-Version: " + cv2.__version__) # open cv version in der Konsole
img = cv2.imread("yoshi.png")               # load yoshi.png vom source folder ins img
cv2.imshow("image", img)            # oeffne  das geladenen yoshi oben in einem Fenster mit "image" Bezeichnung (erstes Fesnter)
cv2.waitKey(0)          #warte auf beliebige Keydruck
cv2.destroyAllWindows() #wenn ein Key gedrueckt, schliess Fenster

#--------------aufgabe 4.2----------------

height, width, channels = img.shape # kriegt das image dimensions
print(f"Width: {width}, Height: {height}, Channels: {channels}")    # Breite, Höhe und Anzahl der Farbkanäle auf der Konsole auszugeben

img_float = img.astype(np.float32)   # Bilddatenformat auf Fließkomma zu ändern
print("Converted image data type:", img_float.dtype)    #output ins Fenster

#float32 image kann nur Integers zwischen 0-255 speichern
cv2.imshow("Image (uint8)", np.uint8(img_float))    # oeffne das uint8 yoshi oben in einem Fenster mit "image" Bezeichnung (erstes Fesnter)
cv2.waitKey(0)                                               # Bild anzuzeigen, bis eine Taste gedrückt wird (sowohl als uint8 als auch als Float)
cv2.destroyAllWindows()

#float32 image kann echte Nummern speichern, also wie 23.90, 254.5, etc
cv2.imshow("Image (float32)", img)    # oeffne das float32 yoshi oben in einem Fenster mit "image" Bezeichnung (erstes Fesnter)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Calculate the center of the image
center_x, center_y = width // 2, height // 2

# Quadrat top left bis Quadrat bottom right, also Zeichnung der Quadrat. -5 -4 ... 4 5 ist genau 10 Pixeln
#in open cv x steigt je mehr rechts, y steigt je mehr unten
start_x, start_y = center_x - 5, center_y - 5   # top left
end_x, end_y = center_x + 5, center_y + 5       # bottom right

# Zeichnen der rote Quadrat
cv2.rectangle(img, (start_x, start_y), (end_x, end_y), (0, 0, 255), -1) #0,0,255 ist rot, -1 damit volle rot
cv2.imshow("Image with Red Square", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

img[::5, :] = 0     #slice yoshi img, [jede 5. row, fuer alle Spalte] set das 5. pixel row als = 0 (schwarz)
cv2.imshow("Image with Black Rows", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Save the modified image
cv2.imwrite("modified_yoshi.png", img)
print("Image saved as 'modified_yoshi.png'")

#-----------------aufgabe 4.3---------------------

yoshi = cv2.imread("yoshi.png")                      # lade yoshi.png in yoshi
mask = cv2.imread("mask.png", cv2.IMREAD_GRAYSCALE)  # kuemmere auf nur white, wird mit BGR sehr kompliziert

#error handling
if yoshi is None or mask is None:
    print("Error: One or both images could not be loaded!")
    exit()

yoshi_hsv = cv2.cvtColor(yoshi, cv2.COLOR_BGR2HSV)      # Yoshi-Bild in den HSV-Farbraum umwandeln

white_pixels = (mask == 255)        # mark jede white pixels im mask (value = 255)

new_hue = 120  # 120 ist purple
yoshi_hsv[white_pixels, 0] = new_hue  # fuer jede white pixels in mask, wandle in purple um

# opencv erwartet BGR, also wandle wieder im BGR nach dem Umwandlung von gruen -> purple
yoshi_bgr_modified = cv2.cvtColor(yoshi_hsv, cv2.COLOR_HSV2BGR) #HSV to BGR

# oeffne das mmodified (purple) yoshi oben in einem Fenster
cv2.imshow("Modified Yoshi", yoshi_bgr_modified)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Optional: Schieberegler, um den H-Wert manuell auf beliebige Werte einzustellen
def update_hue(val):
    yoshi_hsv[white_pixels, 0] = val    #value vom Slider ins yoshi_hsv die Farbe aendern
    updated_bgr = cv2.cvtColor(yoshi_hsv, cv2.COLOR_HSV2BGR)    #setze alle white pixeln vom mask (im yoshi_hsv schon definiert oben) in die neue Farbe
    cv2.imshow("Modified Yoshi with Slider", updated_bgr)   #zeigen die Aenderung direkt im Fenster

cv2.namedWindow("Modified Yoshi with Slider")

#slider range 0-179 also valid HSV range, die pass die Value der Slider ins update_hue
cv2.createTrackbar("Hue", "Modified Yoshi with Slider", 0, 179, update_hue)

cv2.setTrackbarPos("Hue", "Modified Yoshi with Slider", new_hue)   # setze default hue value als new_hue (purple oben)
cv2.imshow("Modified Yoshi with Slider", yoshi_bgr_modified)    #zeigen die purple default yoshi im Fenster
cv2.waitKey(0)
cv2.destroyAllWindows()


#------------------aufgabe 4.4-------------------

import cv2
import numpy as np

# zwei Bilder als "Input" und "Target" und wandeln Sie sie in Fließkommazahlen um
img_input = cv2.imread("FigSource.png")
img_target = cv2.imread("FigTarget.png")

#ich hab probiert in Fliesskommazahlen zu arbeiten aber Ergebnis ist wie blaue Filter im Bild

# Konvertierung beide Bilder in den Lab-Farbraum
img_input_LAB = cv2.cvtColor(img_input, cv2.COLOR_BGR2LAB)
img_target_LAB = cv2.cvtColor(img_target, cv2.COLOR_BGR2LAB)

input_L_channel, input_A_channel, input_B_channel = cv2.split(img_input_LAB)    #split Bild in 3 L (lightness) A(green red) B(blue yellow) Bilder
target_L_channel, target_A_channel, target_B_channel = cv2.split(img_target_LAB)

def adjustChannels(input_channel, target_channel):
    # i) Subtrahierung des Mittelwert des Input von dem Input
    input_mean = np.mean(input_channel)     #mittlewert kriegen
    input_channel = input_channel - input_mean

    input_std = np.std(input_channel)           # Standardabweichung des inputs
    input_channel = input_channel / input_std   # ii)  Teileung des inputs durch Standardabweichung

    target_std = np.std(target_channel)         # Standardabweichung des targets
    input_channel = input_channel * target_std      # iii) multiplizierung des input und std target

    target_mean = np.mean(target_channel)       #  Mittelwert des Target
    input_channel = input_channel + target_mean     # iv) Addierung des Mittelwertes

    return input_channel

adjusted_l = adjustChannels(input_L_channel, target_L_channel)
adjusted_a = adjustChannels(input_A_channel, target_A_channel)
adjusted_b = adjustChannels(input_B_channel, target_B_channel)

adjusted_lab = cv2.merge((adjusted_l, adjusted_a, adjusted_b))      # merge die LAB channels mit .merge
adjusted_lab = np.clip(adjusted_lab, 0, 255)            # setzt die min und max der Werte zwischen 0-255 (BGR Range), weil manche pixel kann < 0 oder > 255 nach dem adjustments
adjusted_lab = adjusted_lab.astype(np.uint8)                        # konvertierung in uint8 fuers Outputbild

#4) Konvertierung input zurueck in BGR
adjusted_RGB = cv2.cvtColor(adjusted_lab, cv2.COLOR_LAB2BGR)

cv2.imshow("Original image", img_input)
cv2.imshow("Target image", img_target)
cv2.imshow("Adjusted Image", adjusted_RGB)
cv2.waitKey(0)
cv2.destroyAllWindows()