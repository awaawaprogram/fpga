#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <list>
#include <mutex>
#include <thread>
#include <vector>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <fcntl.h>
#include <string.h>
#include <time.h>
#include "yolov2.h"

// For first YOLO2 IP
#define YOLO2_BASEADDR_0 0x00000000
#define WEIGHT_BASE_0    0x60000000
#define BETA_BASE_0      0x6C25F000
#define MEM_BASE_0       0x6C400000

// For second YOLO2 IP
#define YOLO2_BASEADDR_1 0x00020000
#define WEIGHT_BASE_1    0x70000000
#define BETA_BASE_1      0x7C25F000
#define MEM_BASE_1       0x7C400000

void output_text(
  const std::string& image_id,
  detection* dets,
  int n_boxes,
  int n_classes,
  char **names,
  float thresh,
  int im_w,
  int im_h
) {
  std::string txt_path = "results/" + image_id + ".txt";
  std::ofstream ofs(txt_path);
  if (!ofs) return;
  for (int i = 0; i < n_boxes; ++i) {
    for (int j = 0; j < n_classes; ++j) {
      if (dets[i].prob[j] > thresh) {
        box b = dets[i].bbox;
        int left  = static_cast<int>((b.x - b.w/2.f) * im_w);
        int right = static_cast<int>((b.x + b.w/2.f) * im_w);
        int top   = static_cast<int>((b.y - b.h/2.f) * im_h);
        int bot   = static_cast<int>((b.y + b.h/2.f) * im_h);
        left = std::max(0, left);
        right = std::min(im_w - 1, right);
        top = std::max(0, top);
        bot = std::min(im_h - 1, bot);
        std::string class_name = names[j];
        class_name.erase(std::remove(class_name.begin(), class_name.end(), '\n'), class_name.end()); // Remove newlines
        class_name.erase(std::remove(class_name.begin(), class_name.end(), '\r'), class_name.end()); // Remove carriage returns
        std::replace(class_name.begin(), class_name.end(), ' ', '_'); // Replace spaces with underscores
        ofs << class_name << " " << std::setprecision(6) << dets[i].prob[j] << " " << left << " " << top << " " << right << " " << bot << "\n";
      }
    }
  }
}

int main(int argc, char *argv[])
{
  if (argc < 2) {
    printf("Enter the path to the dataset directory\n");
    return EXIT_FAILURE;
  }

  if (!std::filesystem::create_directory("results")) {
    printf("Failed to create results/ directory for output\n");
    return 1;
  }

  printf("Commence the programme (singlethread)\n");

  double t0 = what_time_is_it_now();
  double t1 = 0.0;

  float *input = nullptr;
  int n_boxes = 0;

  float nms=.45;
  float thresh = .5;
  float hier_thresh = .5;

  // Configuration
  char **names = get_labels("labels.txt");
  image **alphabet = load_alphabet();
  network *net = load_network("yolov2.cfg");
  set_batch_network(net, 1);

  for (const auto& entry : std::filesystem::directory_iterator(argv[1])) {
    if (entry.is_regular_file()) {
      auto ext = entry.path().extension().string();
      std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
      if (ext == ".jpg" || ext == ".jpeg") {
        // Image loading
        image im = load_image_stb((char*)entry.path().string().c_str(), 3);

        // Image preprocess
        //image sized = letterbox_image(im, 416, 416);
        image sized = letterbox_image(im, 224, 224);
        layer l = net->layers[net->n-1];
        input = sized.data;

        // Inference
        yolov2_hls_ps(net, input, YOLO2_BASEADDR_0, MEM_BASE_0, WEIGHT_BASE_0, BETA_BASE_0);

        // Output the result image
        detection *dets = get_network_boxes(net, im.w, im.h, thresh, hier_thresh, 0, 1, &n_boxes);
        if (nms) do_nms_sort(dets, n_boxes, l.classes, nms);
        draw_detections(im, dets, n_boxes, thresh, names, alphabet, l.classes);
        std::string out_path = "results/" + entry.path().stem().string();
        save_image_jpg(im, out_path.c_str(), 90);

        // Output detections for mAP
        std::string image_id = entry.path().stem().string();
        output_text(image_id, dets, n_boxes, l.classes, names, thresh, im.w, im.h);

        // Free memories
        free_detections(dets, n_boxes);
        free_image(im);
        free_image(sized);
      }
    }
  }

  t1 = what_time_is_it_now();
  printf("The whole process ended in %.2f [s]\n", t1-t0);

  return 0;
}
