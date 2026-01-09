function road_car_grid_app()
    % ==========================================================
    %  ROAD SEGMENTATION + YOLO TINY v2 CAR & OBJECT DETECTION
    %  + RANSAC LEFT/RIGHT LANE LINES
    %  + LEFT / FRONT / RIGHT  +  FAR / CLOSE / CLOSER (for vehicles)
    %  + Detects: car, truck, bus, motorbike, person, traffic light, stop sign
    %
    %  Distance class by bottom position of box:
    %     FAR    : y_bottom < d1 * H
    %     CLOSE  : d1 * H <= y_bottom < d2 * H
    %     CLOSER : y_bottom >= d2 * H
    %
    %  Requires:
    %   - Computer Vision Toolbox
    %   - Deep Learning Toolbox
    %   - YOLOv2 object detection support package ("tiny-yolov2-coco")
    % ==========================================================
    clc; close all;

    % === CHANGE IMAGE PATH ===
    imageFile = '/MATLAB Drive/LANE_DETECTION/3.jpg';

    if ~isfile(imageFile)
        error('Image file "%s" not found.', imageFile);
    end

    I = imread(imageFile);
    [H, W, ~] = size(I);

    % ---------------- 1) ROAD SEGMENTATION --------------------
    [roadMaskBinary, roadOverlay] = segment_road_region(I);

    imwrite(roadMaskBinary, "roadMask_binary.png");
    imwrite(roadOverlay,     "roadOverlay.png");

    roadMaskLogical = roadMaskBinary > 0;

    % ---------------- 2) YOLO OBJECT DETECTION ---------------
    detector = yolov4ObjectDetector('csp-darknet53-coco');
    %detector = yolov4ObjectDetector('tiny-yolov4-coco'); %for faster and
    %lower accuracy


    [bboxes, scores, labels] = detect(detector, I, 'ExecutionEnvironment','cpu');
    strLabels = string(labels);

    % Vehicle classes (for lane & distance classification)
    vehicleClasses = ["car","truck","bus","motorbike"];
    isVeh = ismember(strLabels, vehicleClasses);

    bboxesV = bboxes(isVeh,:);      % vehicles
    scoresV = scores(isVeh);
    labelsV = labels(isVeh);

    % Other road-relevant objects: person, traffic light, stop sign
    otherClasses = ["person","traffic light","stop sign"];
    isOther = ismember(strLabels, otherClasses);

    bboxesO = bboxes(isOther,:);    % other objects
    scoresO = scores(isOther);
    labelsO = labels(isOther);

    % ---------------- 3) PURPLE SKY / TREES (NOT OBJECTS) ----
    J = double(I)/255;
    purple = [0.7 0 0.7];
    alphaP = 0.45;

    nonRoadMask = ~roadMaskLogical;

    % build one mask for ALL detected objects (vehicles + others)
    objMask = false(H,W);
    allForMask = [bboxesV; bboxesO];

    for k = 1:size(allForMask,1)
        x1 = max(1, round(allForMask(k,1)));
        y1 = max(1, round(allForMask(k,2)));
        x2 = min(W, round(allForMask(k,1)+allForMask(k,3)-1));
        y2 = min(H, round(allForMask(k,2)+allForMask(k,4)-1));
        objMask(y1:y2, x1:x2) = true;
    end

    % purple = non-road AND not inside any detected object
    purpleMask = nonRoadMask & ~objMask;

    for ch = 1:3
        chan = J(:,:,ch);
        chan(purpleMask) = (1-alphaP)*chan(purpleMask) + alphaP*purple(ch);
        J(:,:,ch) = chan;
    end

    Ibase = uint8(max(min(J,1),0)*255);

    % If no detections at all, just save tinted image and return
    if isempty(bboxesV) && isempty(bboxesO)
        imwrite(Ibase,"carDetection_grid.png");
        return;
    end

    % ---------------- 4) RANSAC LANE LINE ESTIMATION ---------- (for vehicles)
    [lane.mL, lane.cL] = ransac_lane(roadMaskLogical, 'left');
    [lane.mR, lane.cR] = ransac_lane(roadMaskLogical, 'right');

    lane.vanY = round(0.35*H);     % fixed triangle top Y
    lane.vanX = round(W/2);        % fixed triangle top X

    lane.baseLeftX  = round(0.05*W);
    lane.baseRightX = round(0.95*W);

    % ---------------- 5) CLASSIFY VEHICLES (SIDE + DISTANCE) ---
    laneSide   = cell(numel(scoresV),1);   % LEFT / FRONT / RIGHT
    distClass  = cell(numel(scoresV),1);   % FAR / CLOSE / CLOSER

    marginPix = 5;

    % distance thresholds (bottom of box)
    d1 = 0.5 * H;   % FAR vs CLOSE
    d2 = 0.8 * H;   % CLOSE vs CLOSER (must be > d1)

    for k = 1:numel(scoresV)

        bb = bboxesV(k,:);   % [x y w h]

        % bottom-center position of car box
        xC = bb(1) + bb(3)/2;
        yC = bb(2) + bb(4);
        yC = min(max(1, yC), H);

        % --- Distance classification ---
        if yC < d1
            distClass{k} = 'FAR';
        elseif yC < d2
            distClass{k} = 'CLOSE';
        else
            distClass{k} = 'CLOSER';
        end

        % --- Side classification using RANSAC lines ---
        xOnLeft  = (yC - lane.cL) / lane.mL;
        xOnRight = (yC - lane.cR) / lane.mR;

        if xC < xOnLeft - marginPix
            laneSide{k} = 'LEFT';
        elseif xC > xOnRight + marginPix
            laneSide{k} = 'RIGHT';
        else
            laneSide{k} = 'FRONT';
        end
    end

    % --------- 6) BUILD ANNOTATIONS FOR VEHICLES --------------
    % e.g. "car (FRONT, CLOSER) 0.82"
    annoVeh = cell(numel(scoresV),1);
    for k = 1:numel(scoresV)
        annoVeh{k} = sprintf('%s (%s, %s) %.2f', ...
                             string(labelsV(k)), laneSide{k}, distClass{k}, scoresV(k));
    end

    % --------- 7) ANNOTATIONS FOR OTHER OBJECTS ---------------
    % e.g. "person 0.90", "traffic light 0.88"
    annoOther = cell(numel(scoresO),1);
    for k = 1:numel(scoresO)
        annoOther{k} = sprintf('%s %.2f', ...
                               string(labelsO(k)), scoresO(k));
    end

    % --------- 8) COMBINE AND DRAW ALL BOXES ------------------
    allBoxes = [bboxesV; bboxesO];
    allAnno  = [annoVeh;  annoOther];

    Iout = insertObjectAnnotation(Ibase,'rectangle',allBoxes,allAnno, ...
                                  'Color','yellow','LineWidth',3);

    % ---------------- 9) DRAW RANSAC LANE LINES ---------------
    figure; imshow(Iout); hold on;

    title("Vehicles & Objects with RANSAC Lane Lines + Distance");

    % draw triangle lane borders
    plot([lane.baseLeftX,  lane.vanX],[H, lane.vanY],'r-','LineWidth',2);
    plot([lane.baseRightX, lane.vanX],[H, lane.vanY],'r-','LineWidth',2);

    % labels
    text(lane.baseLeftX+40, H-30, 'LEFT', ...
        'Color','red','FontSize',12,'FontWeight','bold');

    text(lane.vanX, lane.vanY-20, 'FRONT', ...
        'Color','red','FontSize',12,'FontWeight','bold', ...
        'HorizontalAlignment','center');

    text(lane.baseRightX-40, H-30,'RIGHT', ...
        'Color','red','FontSize',12,'FontWeight','bold', ...
        'HorizontalAlignment','right');

    hold off;

    imwrite(Iout,'carDetection_grid.png');

    fprintf("\nSaved files:\n");
    fprintf("  roadMask_binary.png\n");
    fprintf("  roadOverlay.png\n");
    fprintf("  carDetection_grid.png\n");
end


% ==========================================================
%          SIMPLE RANSAC FOR ONE LANE SIDE
% ==========================================================
function [bestM, bestB] = ransac_lane(mask, side)

    [H, W] = size(mask);

    % Collect all road pixels on chosen side
    if side == "left"
        [y,x] = find(mask(:,1:round(W/2)));
    else
        [y,x] = find(mask(:,round(W/2):W));
        x = x + round(W/2) - 1;
    end

    if numel(x) < 20
        bestM = -1;
        bestB = H;
        return;
    end

    % RANSAC
    N = numel(x);
    bestInliers = 0;
    bestM = -1;
    bestB = H;

    for i = 1:400
        idx = randperm(N,2);
        x1 = x(idx(1)); y1 = y(idx(1));
        x2 = x(idx(2)); y2 = y(idx(2));

        if x2 == x1, continue; end

        m = (y2 - y1)/(x2 - x1);
        b = y1 - m*x1;

        d = abs(m*x - y + b)/sqrt(m^2 + 1);
        inliers = sum(d < 3);

        if inliers > bestInliers
            bestInliers = inliers;
            bestM = m;
            bestB = b;
        end
    end
end


% ==========================================================
%              ROAD SEGMENTATION FUNCTION
% ==========================================================
function [maskOut, overlay] = segment_road_region(frame)

    I = double(frame)/255;
    [H, W, ~] = size(I);

    R = I(:,:,1); G = I(:,:,2); B = I(:,:,3);

    maxRGB = max(max(R,G),B);
    minRGB = min(min(R,G),B);

    V = maxRGB;
    S = (maxRGB - minRGB)./(maxRGB + eps);

    roiStartY = round(0.45*H);

    centerX = round(W/2);
    centerY = H - round(0.03*H);

    patchHalfW = round(0.10*W);
    patchHalfH = round(0.05*H);

    x1 = max(1, centerX - patchHalfW);
    x2 = min(W, centerX + patchHalfW);
    y1 = max(roiStartY, centerY - patchHalfH);
    y2 = min(H, centerY + patchHalfH);

    patchS = S(y1:y2, x1:x2);
    patchV = V(y1:y2, x1:x2);

    satScore   = patchS;
    brightScore = abs(patchV - 0.5);
    totalScore = satScore + brightScore;

    [~, idxMin] = min(totalScore(:));
    [py,px] = ind2sub(size(totalScore), idxMin);

    seedX = x1 + px - 1;
    seedY = y1 + py - 1;

    seedS = S(seedY, seedX);
    seedV = V(seedY, seedX);

    mask = false(H,W);
    visited = false(H,W);

    queue = zeros(H*W,1,'uint32');
    head = 1; tail = 1;

    seedIndex = uint32(sub2ind([H W], seedY, seedX));

    queue(tail)   = seedIndex;
    visited(seedIndex) = true;
    mask(seedIndex)    = true;

    maxDist = 0.18;

    while head <= tail
        idx = queue(head); head = head + 1;
        [y,x] = ind2sub([H W], double(idx));

        neigh = [y-1,x; y+1,x; y,x-1; y,x+1];

        for k = 1:4
            yy = neigh(k,1);
            xx = neigh(k,2);

            if yy < roiStartY || yy > H || xx < 1 || xx > W
                continue;
            end

            if visited(yy,xx)
                continue;
            end

            visited(yy,xx) = true;

            d = sqrt((S(yy,xx)-seedS)^2 + (V(yy,xx)-seedV)^2);

            if d < maxDist
                mask(yy,xx) = true;
                tail = tail + 1;
                queue(tail) = uint32(sub2ind([H W], yy, xx));
            end
        end
    end

    % 3x3 majority filter
    K = ones(3,3);
    convRes = conv2(double(mask), K, 'same');
    maskSmooth = convRes >= 5;

    maskSmooth(1:roiStartY-1,:) = false;

    maskOut = uint8(maskSmooth * 255);

    % overlay
    overlay = I;
    green = [0 1 0];
    alpha = 0.4;

    [yy,xx] = find(maskSmooth);
    for k = 1:numel(yy)
        r = yy(k); c = xx(k);
        overlay(r,c,:) = (1-alpha)*overlay(r,c,:) + alpha*reshape(green,1,1,3);
    end

    overlay = uint8(overlay*255);
end
