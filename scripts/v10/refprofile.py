
import cv2, numpy as np
A='/home/box/agent-data/agents/d949f829-cd46-49a0-8904-4d3ef2a55588/attachments/'
p=cv2.imread(A+'c72aa84338a1b86ef9e04535f5f41f866cd18298c2a0077c72015352cf527d28.png')
hsv=cv2.cvtColor(p,cv2.COLOR_BGR2HSV).astype(int)
H,W=p.shape[:2]
print('portrait', H, W)
# find watch vertical center by looking at gold bracelet column
# scan center
cx = W//2
print('center col', cx)
for y in range(0,H,4):
    print(y, p[y,cx].tolist(), 'hue', hsv[y,cx,0]*2, 'sat', hsv[y,cx,1])
