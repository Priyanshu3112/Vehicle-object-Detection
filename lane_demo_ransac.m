
function lane_demo_ransac()
    % === CONFIG: path to your image ===
    imageFile = 'C:\Users\sumon\OneDrive\Documents\MATLAB\LANE_DETECTION\2.png';

    if ~isfile(imageFile)

        error('Image file "%s" not found.', imageFile);
    end

    frame = imread(imageFile);

    % Ask user how many painted lane lines to keep
    nLanes = input('How many painted lane lines do you expect ahead (e.g. 2 or 3)? ');
    if isempty(nLanes) || ~isscalar(nLanes) || nLanes <= 0
        nLanes = 3; % default
        fprintf('Invalid input, using default nLanes = 3.\n');
    end

    overlay = detectPaintedLanes_All(frame, nLanes);

    figure; imshow(overlay);
    title(sprintf('Detected %d lane lines (RANSAC, no toolbox)', nLanes));
end


function overlay = detectPaintedLanes_All(frame, nLanesWanted)
    % ---------- Preprocess ----------
    I = double(frame);
    if max(I(:)) > 1
        I = I / 255;
    end

    [H, W, C] = size(I);
    if C == 3
        R = I(:,:,1); G = I(:,:,2); B = I(:,:,3);
        gray = 0.2989*R + 0.5870*G + 0.1140*B;
    else
        gray = I;
        R = gray; G = gray; B = gray;
    end

    % ---------- 1) Region of interest: bottom ~50% ----------
    roiMask = false(H, W);
    topY = round(0.5 * H);
    roiMask(topY:H, :) = true;

    % ---------- 2) Color mask for painted lines ----------
    brightness = (R + G + B) / 3;

    whiteMask = (brightness > 0.50) & ...
                abs(R-G) < 0.15 & ...
                abs(G-B) < 0.15 & ...
                abs(R-B) < 0.15;

    yellowMask = (R > 0.50) & (G > 0.50) & (B < 0.45) & ...
                 (R - B > 0.12) & (G - B > 0.08);

    colorMask = (whiteMask | yellowMask) & roiMask;

    % ---------- 3) Vertical edges (Sobel X) ----------
    Sx = [1 0 -1; 2 0 -2; 1 0 -1];
    Gx = conv2(gray, Sx, 'same');
    magV = abs(Gx);
    magV = magV / (max(magV(:)) + eps);

    edgeThresh = 0.18;
    edges = (magV > edgeThresh) & colorMask;

    [ys, xs] = find(edges);
    if isempty(xs)
        overlay = frame;
        return;
    end

    % ---------- 4) Multi-line RANSAC (find candidates) ----------
    maxIter     = 500;
    distThresh  = 3.0;
    minInliers  = 12;
    maxLines    = 8;   % we find up to 8, then pick N best

    rawModels = [];
    xsRemain = xs;
    ysRemain = ys;

    for L = 1:maxLines
        [m, b, inlierMask] = ransacLine_general(xsRemain, ysRemain, maxIter, distThresh);

        if isnan(m) || sum(inlierMask) < minInliers
            break;
        end

        model.m = m;
        model.b = b;
        rawModels = [rawModels; model]; %#ok<AGROW>

        xsRemain = xsRemain(~inlierMask);
        ysRemain = ysRemain(~inlierMask);

        if numel(xsRemain) < 2
            break;
        end
    end

    if isempty(rawModels)
        overlay = frame;
        return;
    end

    % ---------- 5) Score each line by how much painted area it covers ----------
    nModels = numel(rawModels);
    scores  = zeros(nModels,1);

    for k = 1:nModels
        m = rawModels(k).m;
        b = rawModels(k).b;

        % sample along line from topY to bottom
        nSamples = 60;
        ySamples = linspace(topY, H, nSamples);
        paintHits = 0;
        validPts  = 0;

        for i = 1:nSamples
            y = ySamples(i);
            x = (y - b) / m;
            x = round(x);
            yy = round(y);
            if x >= 1 && x <= W && yy >= 1 && yy <= H
                validPts = validPts + 1;
                if colorMask(yy, x)
                    paintHits = paintHits + 1;
                end
            end
        end

        if validPts > 0
            fracPaint = paintHits / validPts;
        else
            fracPaint = 0;
        end

        % geometric sanity check: bottom intersection inside image
        xBottom = (H - b) / m;  % y = H
        if xBottom < 1 || xBottom > W
            fracPaint = 0;      % punish lines that don't go through bottom
        end

        scores(k) = fracPaint;
    end

    % ---------- 6) Choose top N lanes based on scores ----------
    [~, idxSorted] = sort(scores, 'descend');

    nKeep = min(nLanesWanted, nModels);
    keepIdx = idxSorted(1:nKeep);

    models = rawModels(keepIdx);

    % ---------- 7) Draw result ----------
    if isa(frame,'uint8')
        overlayD = double(frame)/255;
    else
        overlayD = double(frame);
        if max(overlayD(:)) > 1
            overlayD = overlayD/255;
        end
    end

    red = [1 0 0];
    for k = 1:numel(models)
        overlayD = drawLineModel(overlayD, models(k).m, models(k).b, topY, H, red);
    end

    overlay = uint8(max(min(overlayD,1),0) * 255);
end


function [bestM, bestB, bestInlierMask] = ransacLine_general(xs, ys, maxIter, distThresh)
    n = numel(xs);
    bestM = NaN; bestB = NaN;
    bestInlierMask = false(size(xs));
    bestInliers = 0;

    if n < 2
        return;
    end

    for it = 1:maxIter
        idx = randperm(n, 2);
        x1 = xs(idx(1)); y1 = ys(idx(1));
        x2 = xs(idx(2)); y2 = ys(idx(2));

        dx = x2 - x1;
        if dx == 0
            continue;
        end

        m = (y2 - y1) / dx;

        % reject almost horizontal lines
        if abs(m) < 0.2
            continue;
        end

        b = y1 - m * x1;

        d = pointLineDist(xs, ys, m, b);
        inlierMask = d < distThresh;
        numInliers = sum(inlierMask);

        if numInliers > bestInliers
            bestInliers = numInliers;
            bestM = m;
            bestB = b;
            bestInlierMask = inlierMask;
        end
    end
end


function d = pointLineDist(xs, ys, m, b)
    d = abs(m*xs - ys + b) / sqrt(m^2 + 1);
end


function img = drawLineModel(img, m, b, yTop, yBottom, color)
    [H, W, ~] = size(img);
    yTop    = max(1, yTop);
    yBottom = min(H, yBottom);

    for y = yTop:yBottom
        x = (y - b) / m;
        x = round(x);
        if x >= 1 && x <= W
            for dy = -1:1
                for dx = -1:1
                    yy = y + dy;
                    xx = x + dx;
                    if yy>=1 && yy<=H && xx>=1 && xx<=W
                        for c = 1:3
                            img(yy,xx,c) = 0.8*color(c) + 0.2*img(yy,xx,c);
                        end
                    end
                end
            end
        end
    end
end
