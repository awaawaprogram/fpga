#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <atomic>
#include <string_view>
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

constexpr int kInputSize = 224;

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

  if (!std::filesystem::exists("results") && !std::filesystem::create_directory("results")) {
    printf("Failed to create results/ directory for output\n");
    return 1;
  }

  const std::size_t kMaxWorkers = 2;
  std::size_t worker_count = kMaxWorkers;

  // allow overriding the worker count via optional arguments or env variable
  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    constexpr std::string_view kThreadsPrefix = "--threads=";
    if (arg == "--threads" && i + 1 < argc) {
      worker_count = std::strtoul(argv[++i], nullptr, 10);
    } else if (arg.rfind(kThreadsPrefix, 0) == 0) {
      worker_count = std::strtoul(arg.substr(kThreadsPrefix.size()).c_str(), nullptr, 10);
    }
  }
  if (const char *threads_env = std::getenv("YOLO_THREADS")) {
    auto env_value = std::strtoul(threads_env, nullptr, 10);
    if (env_value > 0) {
      worker_count = env_value;
    }
  }
  if (worker_count == 0) {
    worker_count = 1;
  }
  if (worker_count > kMaxWorkers) {
    worker_count = kMaxWorkers;
  }

  printf("Commence the programme (multithread v2, %zu worker%s)\n",
         worker_count,
         worker_count > 1 ? "s" : "");

  double t0 = what_time_is_it_now();
  double t1 = 0.0;

  const float nms = .45f;
  const float thresh = .5f;
  const float hier_thresh = .5f;

  // Configuration shared across workers
  char **names = get_labels("labels.txt");
  image **alphabet = load_alphabet();

  // Collect target images ahead of time.
  std::vector<std::filesystem::path> image_paths;
  image_paths.reserve(1024);
  for (const auto& entry : std::filesystem::directory_iterator(argv[1])) {
    if (!entry.is_regular_file()) continue;
    auto ext = entry.path().extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    if (ext == ".jpg" || ext == ".jpeg") {
      image_paths.emplace_back(entry.path());
    }
  }

  if (image_paths.empty()) {
    printf("No JPEG images found under the specified directory.\n");
    return EXIT_SUCCESS;
  }

  std::sort(image_paths.begin(), image_paths.end());

  struct CoreConfig {
    network *net;
    unsigned long long yolo_base;
    unsigned long long mem_base;
    unsigned long long weight_base;
    unsigned long long beta_base;
  };

  std::vector<CoreConfig> cores;
  cores.reserve(worker_count);

  auto make_core = [](unsigned long long yolo_base,
                      unsigned long long mem_base,
                      unsigned long long weight_base,
                      unsigned long long beta_base) {
    CoreConfig cfg{};
    cfg.net = load_network("yolov2.cfg");
    set_batch_network(cfg.net, 1);
    cfg.yolo_base = yolo_base;
    cfg.mem_base = mem_base;
    cfg.weight_base = weight_base;
    cfg.beta_base = beta_base;
    return cfg;
  };

  cores.push_back(make_core(YOLO2_BASEADDR_0, MEM_BASE_0, WEIGHT_BASE_0, BETA_BASE_0));
  if (worker_count > 1) {
    cores.push_back(make_core(YOLO2_BASEADDR_1, MEM_BASE_1, WEIGHT_BASE_1, BETA_BASE_1));
  }

  std::atomic<std::size_t> next_index{0};

  auto worker = [&](CoreConfig &core) {
    while (true) {
      const std::size_t index = next_index.fetch_add(1, std::memory_order_relaxed);
      if (index >= image_paths.size()) {
        break;
      }

      const auto &image_path = image_paths[index];
      std::string file_path = image_path.string();
      image im = load_image_stb(const_cast<char*>(file_path.c_str()), 3);
      if (!im.data) {
        printf("Failed to load image: %s\n", file_path.c_str());
        continue;
      }

      image sized = letterbox_image(im, kInputSize, kInputSize);
      float *input = sized.data;

      yolov2_hls_ps(core.net, input, core.yolo_base, core.mem_base, core.weight_base, core.beta_base);

      int n_boxes = 0;
      layer l = core.net->layers[core.net->n - 1];
      detection *dets = get_network_boxes(core.net, im.w, im.h, thresh, hier_thresh, 0, 1, &n_boxes);
      if (nms) {
        do_nms_sort(dets, n_boxes, l.classes, nms);
      }

      draw_detections(im, dets, n_boxes, thresh, names, alphabet, l.classes);
      std::string out_path = "results/" + image_path.stem().string();
      save_image_jpg(im, out_path.c_str(), 90);

      std::string image_id = image_path.stem().string();
      output_text(image_id, dets, n_boxes, l.classes, names, thresh, im.w, im.h);

      free_detections(dets, n_boxes);
      free_image(im);
      free_image(sized);
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(worker_count);
  for (std::size_t i = 0; i < worker_count; ++i) {
    threads.emplace_back(worker, std::ref(cores[i]));
  }

  for (auto &thread : threads) {
    thread.join();
  }

  t1 = what_time_is_it_now();
  printf("The whole process ended in %.2f [s]\n", t1-t0);

  return 0;
}
