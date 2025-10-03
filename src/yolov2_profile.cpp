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
#include "yolov2_acc_opt.h"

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

  double t0 = what_time_is_it_now();
  double t1 = 0.0;

  const float nms = .45f;
  const float thresh = .5f;
  const float hier_thresh = .5f;

  const bool detail_log = (std::getenv("YOLO_PROFILE_DETAIL") != nullptr);

  const std::size_t kMaxWorkers = 2;
  std::size_t worker_count = kMaxWorkers;

  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--threads" && i + 1 < argc) {
      worker_count = std::strtoul(argv[++i], nullptr, 10);
    } else if (arg.rfind("--threads=", 0) == 0) {
      worker_count = std::strtoul(arg.c_str() + 10, nullptr, 10);
    }
  }

  if (const char *threads_env = std::getenv("YOLO_THREADS")) {
    unsigned long env_value = std::strtoul(threads_env, nullptr, 10);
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

  printf("Commence the programme (profiling build, %zu worker%s)\n",
         worker_count,
         worker_count > 1 ? "s" : "");

  // Configuration shared across workers
  char **names = get_labels("labels.txt");
  image **alphabet = load_alphabet();

  // Collect target images in advance so workers can grab them safely.
  std::vector<std::filesystem::path> image_paths;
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
  std::list<std::filesystem::path> image_list(image_paths.begin(), image_paths.end());
  std::mutex list_mutex;

  struct StageStats {
    double load = 0.0;
    double resize = 0.0;
    double infer = 0.0;
    double post = 0.0;
    double output = 0.0;
    double cleanup = 0.0;
    double total = 0.0;
    size_t count = 0;
  };

  std::mutex stats_mutex;
  std::vector<StageStats> all_stats;

  const unsigned long long yolo_bases[kMaxWorkers]   = {YOLO2_BASEADDR_0, YOLO2_BASEADDR_1};
  const unsigned long long mem_bases[kMaxWorkers]    = {MEM_BASE_0, MEM_BASE_1};
  const unsigned long long weight_bases[kMaxWorkers] = {WEIGHT_BASE_0, WEIGHT_BASE_1};
  const unsigned long long beta_bases[kMaxWorkers]   = {BETA_BASE_0, BETA_BASE_1};

  auto worker = [&](std::size_t core_id,
                    network *net,
                    unsigned long long yolo_base,
                    unsigned long long mem_base,
                    unsigned long long weight_base,
                    unsigned long long beta_base) {
    StageStats local_stats;

    while (true) {
      std::filesystem::path image_path;
      {
        std::lock_guard<std::mutex> lock(list_mutex);
        if (image_list.empty()) {
          break;
        }
        image_path = image_list.front();
        image_list.pop_front();
      }

      const double image_start = what_time_is_it_now();
      const std::string file_path = image_path.string();

      double t_load_start = image_start;
      image im = load_image_stb(const_cast<char*>(file_path.c_str()), 3);
      double t_load_end = what_time_is_it_now();
      if (!im.data) {
        printf("Failed to load image: %s\n", file_path.c_str());
        continue;
      }

      image sized = letterbox_image(im, kInputSize, kInputSize);
      double t_resize_end = what_time_is_it_now();

      float *input = sized.data;
      yolov2_hls_ps_opt(core_id,
                        net,
                        input,
                        yolo_base,
                        mem_base,
                        weight_base,
                        beta_base,
                        sized.w,
                        sized.h);
      double t_infer_end = what_time_is_it_now();

      int n_boxes = 0;
      layer l = net->layers[net->n - 1];
      detection *dets = get_network_boxes(net, im.w, im.h, thresh, hier_thresh, 0, 1, &n_boxes);
      if (nms) {
        do_nms_sort(dets, n_boxes, l.classes, nms);
      }
      double t_post_end = what_time_is_it_now();

      draw_detections(im, dets, n_boxes, thresh, names, alphabet, l.classes);
      std::string out_path = "results/" + image_path.stem().string();
      save_image_jpg(im, out_path.c_str(), 90);

      std::string image_id = image_path.stem().string();
      output_text(image_id, dets, n_boxes, l.classes, names, thresh, im.w, im.h);
      double t_output_end = what_time_is_it_now();

      free_detections(dets, n_boxes);
      free_image(im);
      free_image(sized);
      double t_cleanup_end = what_time_is_it_now();

      const double load_time = t_load_end - t_load_start;
      const double resize_time = t_resize_end - t_load_end;
      const double infer_time = t_infer_end - t_resize_end;
      const double post_time = t_post_end - t_infer_end;
      const double output_time = t_output_end - t_post_end;
      const double cleanup_time = t_cleanup_end - t_output_end;
      const double total_time = t_cleanup_end - image_start;

      if (detail_log) {
        printf("[profile] %s | load %.4f s | resize %.4f s | infer %.4f s | post %.4f s | output %.4f s | cleanup %.4f s | total %.4f s\n",
               file_path.c_str(),
               load_time,
               resize_time,
               infer_time,
               post_time,
               output_time,
               cleanup_time,
               total_time);
      }

      local_stats.load += load_time;
      local_stats.resize += resize_time;
      local_stats.infer += infer_time;
      local_stats.post += post_time;
      local_stats.output += output_time;
      local_stats.cleanup += cleanup_time;
      local_stats.total += total_time;
      ++local_stats.count;
    }

    {
      std::lock_guard<std::mutex> lock(stats_mutex);
      all_stats.push_back(local_stats);
    }
  };

  std::vector<network*> nets;
  nets.reserve(worker_count);
  for (std::size_t i = 0; i < worker_count; ++i) {
    network *net = load_network("yolov2.cfg");
    set_batch_network(net, 1);
    nets.push_back(net);
  }

  std::vector<std::thread> threads;
  threads.reserve(worker_count);
  for (std::size_t i = 0; i < worker_count; ++i) {
    threads.emplace_back(worker,
                         i,
                         nets[i],
                         yolo_bases[i],
                         mem_bases[i],
                         weight_bases[i],
                         beta_bases[i]);
  }

  for (auto &thread : threads) {
    thread.join();
  }

  t1 = what_time_is_it_now();
  printf("The whole process ended in %.2f [s]\n", t1-t0);

  StageStats totals;
  for (const auto &stats : all_stats) {
    totals.load += stats.load;
    totals.resize += stats.resize;
    totals.infer += stats.infer;
    totals.post += stats.post;
    totals.output += stats.output;
    totals.cleanup += stats.cleanup;
    totals.total += stats.total;
    totals.count += stats.count;
  }

  if (totals.count > 0) {
    const double count = static_cast<double>(totals.count);
    printf("[profile] processed images : %zu\n", totals.count);
    printf("[profile] total seconds    : load %.4f | resize %.4f | infer %.4f | post %.4f | output %.4f | cleanup %.4f | total %.4f\n",
           totals.load,
           totals.resize,
           totals.infer,
           totals.post,
           totals.output,
           totals.cleanup,
           totals.total);
    printf("[profile] average per image: load %.4f | resize %.4f | infer %.4f | post %.4f | output %.4f | cleanup %.4f | total %.4f\n",
           totals.load / count,
           totals.resize / count,
           totals.infer / count,
           totals.post / count,
           totals.output / count,
           totals.cleanup / count,
           totals.total / count);
  } else {
    printf("[profile] No images were processed.\n");
  }

  return 0;
}
