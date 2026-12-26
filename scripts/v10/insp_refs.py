
import cv2
A='/home/box/agent-data/agents/d949f829-cd46-49a0-8904-4d3ef2a55588/attachments/'
p=cv2.imread(A+'c72aa84338a1b86ef9e04535f5f41f866cd18298c2a0077c72015352cf527d28.png')
b=cv2.imread(A+'a178c5e57f89e24d3be495cfe2cd8584a6e489a9b37d4b76ee91f6f1f7582a2f.png')
cv2.imwrite('/workspace/manifest/v10/insp/ref_portrait_x2.png', cv2.resize(p,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))
cv2.imwrite('/workspace/manifest/v10/insp/ref_banner_x3.png', cv2.resize(b,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
