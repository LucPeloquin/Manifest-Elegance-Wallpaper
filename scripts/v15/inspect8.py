
import numpy as np, cv2
p = cv2.imread('/workspace/manifest/v10/preview_0440.png')
# boost dark bottom
bot = p[880:1080, 640:1280].astype(np.float32)
boost = np.clip(bot*2.2,0,255).astype(np.uint8)
cv2.imwrite('/workspace/manifest/v15/i_bot_boost.png', cv2.resize(boost,None,fx=1.5,fy=1.5,interpolation=cv2.INTER_NEAREST))
top = p[0:180,640:1280]
cv2.imwrite('/workspace/manifest/v15/i_top_full.png', cv2.resize(top,None,fx=1.5,fy=1.5,interpolation=cv2.INTER_NEAREST))
# local contrast stretch
g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
cl = cv2.createCLAHE(3.0,(8,8)).apply(g)
cv2.imwrite('/workspace/manifest/v15/i_clahe_top.png', cv2.resize(cl[0:190,640:1280],None,fx=1.5,fy=1.5))
cv2.imwrite('/workspace/manifest/v15/i_clahe_bot.png', cv2.resize(cl[880:1080,640:1280],None,fx=1.5,fy=1.5))
