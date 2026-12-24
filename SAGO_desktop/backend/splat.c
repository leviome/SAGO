// CPU inference renderer. All arrays are owned by the calling Python process.
#include <math.h>
#include <stdint.h>
#include <stddef.h>

// Output rows: screen center, depth, inverse covariance, axis-aligned extents.
// The view matrix uses row vectors, matching CustomCam.world_view_transform.
void project(int n, int width, int height, float fx, float fy, float modifier,
             const float *view, const float *xyz, const float *rot,
             const float *scale, const float *opacity, float *out) {
    for (int i = 0; i < n; ++i, xyz += 3, rot += 4, scale += 3, out += 8) {
        out[2] = 0;
        if (!(opacity[i] >= 1.f/255)) continue;
        float p[3];
        for (int j = 0; j < 3; ++j)
            p[j] = xyz[0]*view[j] + xyz[1]*view[4+j] + xyz[2]*view[8+j] + view[12+j];
        if (!(p[2] > .2f) || !isfinite(p[2])) continue;
        float u = p[0]/p[2], v = p[1]/p[2];
        float cx = u*fx + .5f*(width-1), cy = v*fy + .5f*(height-1);
        if (!isfinite(cx) || !isfinite(cy)) continue;
        float w = rot[0], x = rot[1], y = rot[2], z = rot[3];
        float r[3][3] = {
            {1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)},
            {2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)},
            {2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)}
        };
        // Project the three scaled axes through the perspective Jacobian.
        // The 0.3 pixel variance prevents singular subpixel footprints.
        float a = .3f, b = 0, c = .3f;
        float limit_x = .65f*width/fx, limit_y = .65f*height/fy;
        u = fminf(limit_x, fmaxf(-limit_x, u));
        v = fminf(limit_y, fmaxf(-limit_y, v));
        for (int j = 0; j < 3; ++j) {
            float dx = 0, dy = 0;
            for (int k = 0; k < 3; ++k) {
                dx += (view[4*k] - u*view[4*k+2])*r[k][j];
                dy += (view[4*k+1] - v*view[4*k+2])*r[k][j];
            }
            dx *= fx*scale[j]*modifier/p[2];
            dy *= fy*scale[j]*modifier/p[2];
            a += dx*dx; b += dx*dy; c += dy*dy;
        }
        float det = a*c-b*b;
        if (!(det > 0) || !isfinite(det)) continue;
        float rx = 3*sqrtf(a), ry = 3*sqrtf(c);
        if (cx+rx < 0 || cy+ry < 0 || cx-rx >= width || cy-ry >= height) continue;
        out[0] = cx; out[1] = cy; out[2] = p[2];
        out[3] = c/det; out[4] = -b/det; out[5] = a/det;
        out[6] = rx; out[7] = ry;
    }
}

// Each call writes a disjoint interval of scanlines in front-to-back order.
void composite(int n, int width, int start, int end, const int32_t *order,
               const float *proj, const float *rgb, const float *opacity,
               const float *bg, float *output, int32_t *owners) {
    for (int j = 0; j < n; ++j) {
        int i = order[j];
        const float *g = proj + 8*(size_t)i;
        if (g[1]+g[7] < start || g[1]-g[7] >= end) continue;
        int x0 = (int)fmaxf(0, ceilf(g[0]-g[6]));
        int x1 = (int)fminf(width-1, g[0]+g[6]);
        int y0 = (int)fmaxf(start, ceilf(g[1]-g[7]));
        int y1 = (int)fminf(end-1, g[1]+g[7]);
        for (int y = y0; y <= y1; ++y) {
            float dy = y-g[1];
            for (int x = x0; x <= x1; ++x) {
                int pixel = y*width+x;
                float *dst = output + 5*pixel;
                float remaining = 1-dst[4];
                if (remaining < .0001f) continue;
                float dx = x-g[0];
                float d2 = g[3]*dx*dx + 2*g[4]*dx*dy + g[5]*dy*dy;
                if (d2 > 9) continue;
                float alpha = fminf(.99f, opacity[i]*expf(-.5f*d2));
                if (alpha < 1.f/255) continue;
                if (owners[pixel] < 0) owners[pixel] = i;
                float weight = remaining*alpha;
                for (int c = 0; c < 3; ++c) dst[c] += weight*rgb[3*(size_t)i+c];
                dst[3] += weight*g[2];
                dst[4] += weight;
            }
        }
    }
    for (int pixel = start*width; pixel < end*width; ++pixel) {
        float *dst = output + 5*pixel;
        for (int c = 0; c < 3; ++c) dst[c] += (1-dst[4])*bg[c];
        if (dst[4] > 0) dst[3] /= dst[4];
    }
}
