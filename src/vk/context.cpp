#include "vk/context.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#include "vk/gpu_family.hpp"
#include "vk/memory.hpp"

namespace rue::vk {

const char* result_name(VkResult r) {
  switch (r) {
    case VK_SUCCESS: return "VK_SUCCESS";
    case VK_NOT_READY: return "VK_NOT_READY";
    case VK_TIMEOUT: return "VK_TIMEOUT";
    case VK_INCOMPLETE: return "VK_INCOMPLETE";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
    case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
    case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
    case VK_ERROR_FORMAT_NOT_SUPPORTED: return "VK_ERROR_FORMAT_NOT_SUPPORTED";
    case VK_ERROR_FRAGMENTED_POOL: return "VK_ERROR_FRAGMENTED_POOL";
    case VK_ERROR_UNKNOWN: return "VK_ERROR_UNKNOWN";
    case VK_ERROR_INVALID_SHADER_NV: return "VK_ERROR_INVALID_SHADER_NV";
    default: return "VkResult(other)";
  }
}

void vk_fail(VkResult r, const char* what, const char* file, int line) {
  const char* slash = std::strrchr(file, '/');
  fail("%s failed: %s (%d) at %s:%d", what, result_name(r), static_cast<int>(r), slash ? slash + 1 : file, line);
}

namespace {

constexpr VkMemoryPropertyFlags kUsableMemBits = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

std::string lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

VKAPI_ATTR VkBool32 VKAPI_CALL debug_cb(VkDebugUtilsMessageSeverityFlagBitsEXT sev, VkDebugUtilsMessageTypeFlagsEXT,
                                        const VkDebugUtilsMessengerCallbackDataEXT* d, void*) {
  if (sev & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
    RUE_ERROR("[vulkan] %s", d->pMessage);
  else if (sev & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT)
    RUE_WARN("[vulkan] %s", d->pMessage);
  return VK_FALSE;
}

std::string version_str(uint32_t v) {
  return strf("%u.%u.%u", VK_API_VERSION_MAJOR(v), VK_API_VERSION_MINOR(v), VK_API_VERSION_PATCH(v));
}

struct PhysSummary {
  VkPhysicalDevice pd;
  VkPhysicalDeviceProperties props;
};

}  // namespace

Context::Context() : Context(Options{}) {}

Context::Context(const Options& opts) {
  try {
    no_direct_map_ = env_flag("RUE_NO_DIRECT_MAP");
    create_instance(opts);
    pick_device(opts);
    check_and_create_device(opts);
  } catch (...) {
    // members that were created are released by the destructor body; run it by hand because the constructor threw
    staging_.reset();
    if (oneshot_fence_) vkDestroyFence(dev_, oneshot_fence_, nullptr);
    if (oneshot_pool_) vkDestroyCommandPool(dev_, oneshot_pool_, nullptr);
    if (driver_cache_) vkDestroyPipelineCache(dev_, driver_cache_, nullptr);
    if (layout_) vkDestroyPipelineLayout(dev_, layout_, nullptr);
    if (dev_) vkDestroyDevice(dev_, nullptr);
    if (messenger_) {
      auto fn = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
      if (fn) fn(instance_, messenger_, nullptr);
    }
    if (instance_) vkDestroyInstance(instance_, nullptr);
    throw;
  }
}

Context::~Context() {
  staging_.reset();
  if (dev_) vkDeviceWaitIdle(dev_);
  if (oneshot_fence_) vkDestroyFence(dev_, oneshot_fence_, nullptr);
  if (oneshot_pool_) vkDestroyCommandPool(dev_, oneshot_pool_, nullptr);
  if (driver_cache_) vkDestroyPipelineCache(dev_, driver_cache_, nullptr);
  if (layout_) vkDestroyPipelineLayout(dev_, layout_, nullptr);
  if (dev_) vkDestroyDevice(dev_, nullptr);
  if (messenger_) {
    auto fn = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
    if (fn) fn(instance_, messenger_, nullptr);
  }
  if (instance_) vkDestroyInstance(instance_, nullptr);
}

void Context::create_instance(const Options& opts) {
  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  ai.pApplicationName = "rue";
  ai.applicationVersion = 1;
  ai.pEngineName = "radeon-ultra-engine";
  ai.apiVersion = VK_API_VERSION_1_3;

  std::vector<const char*> layers, exts;
  const bool want_validation = opts.validation || env_flag("RUE_VK_VALIDATION");
  bool have_debug_utils = false;
  if (want_validation) {
    uint32_t n = 0;
    vkEnumerateInstanceLayerProperties(&n, nullptr);
    std::vector<VkLayerProperties> lp(n);
    vkEnumerateInstanceLayerProperties(&n, lp.data());
    bool found = false;
    for (auto& l : lp)
      if (!std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation")) found = true;
    if (found) {
      layers.push_back("VK_LAYER_KHRONOS_validation");
      uint32_t ne = 0;
      vkEnumerateInstanceExtensionProperties(nullptr, &ne, nullptr);
      std::vector<VkExtensionProperties> ep(ne);
      vkEnumerateInstanceExtensionProperties(nullptr, &ne, ep.data());
      for (auto& e : ep)
        if (!std::strcmp(e.extensionName, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) have_debug_utils = true;
      if (have_debug_utils) exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    } else {
      RUE_WARN("validation requested but VK_LAYER_KHRONOS_validation is not installed");
    }
  }
  // RADV exposes its SDMA engine as a transfer-only family only on request (driconf option, read at instance creation). Without it
  // the copy queue is a second compute queue, where RADV runs buffer copies as compute shaders beside the main queue's work
  // (M5 Nano lru fill=async on the RX 7900 XT: decode 42.7 tok/s on a compute queue, 60.3 on SDMA, 49.6 with the fills in line).
  // Only with Options::copy_queue; an explicit setting in the environment wins.
  if (opts.copy_queue) setenv("radv_enable_transfer_queue", "true", 0);
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &ai;
  ici.enabledLayerCount = static_cast<uint32_t>(layers.size());
  ici.ppEnabledLayerNames = layers.data();
  ici.enabledExtensionCount = static_cast<uint32_t>(exts.size());
  ici.ppEnabledExtensionNames = exts.data();
  VkResult r = vkCreateInstance(&ici, nullptr, &instance_);
  if (r != VK_SUCCESS) fail("vkCreateInstance (Vulkan 1.3) failed: %s: is a Vulkan driver (ICD) installed?", result_name(r));
  if (!layers.empty() && have_debug_utils) {
    auto fn = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
    if (fn) {
      VkDebugUtilsMessengerCreateInfoEXT mi{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
      mi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
      mi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                       VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
      mi.pfnUserCallback = debug_cb;
      fn(instance_, &mi, nullptr, &messenger_);
    }
  }
}

void Context::pick_device(const Options& opts) {
  uint32_t n = 0;
  RUE_VK(vkEnumeratePhysicalDevices(instance_, &n, nullptr));
  std::vector<VkPhysicalDevice> pds(n);
  if (n) RUE_VK(vkEnumeratePhysicalDevices(instance_, &n, pds.data()));
  std::vector<PhysSummary> devs;
  std::string listing;
  for (uint32_t i = 0; i < n; ++i) {
    PhysSummary s;
    s.pd = pds[i];
    vkGetPhysicalDeviceProperties(pds[i], &s.props);
    devs.push_back(s);
    listing += strf("\n  [%u] %s (vendor 0x%04x, device 0x%04x)", i, s.props.deviceName, s.props.vendorID, s.props.deviceID);
  }
  std::string want = opts.device.empty() ? env_str("RUE_DEVICE") : opts.device;
  int pick = -1;
  if (want.empty()) {
    // the first RDNA3 desktop card (Navi 31 / 32 / 33, gpu_family.hpp); with several of them RUE_DEVICE chooses
    for (uint32_t i = 0; i < n; ++i)
      if (classify_gpu(devs[i].props.vendorID, devs[i].props.deviceID, devs[i].props.deviceName) != GpuFamily::Unknown) {
        pick = static_cast<int>(i);
        break;
      }
    if (pick < 0)
      fail("no supported graphics card found: the engine is written for AMD RDNA3 desktop cards (RX 7900 XTX / XT / GRE, 7800 XT, 7700 XT, 7600 / 7600 XT; "
           "Navi 31 / 32 / 33) under the Mesa RADV driver; Vulkan devices:%s\nset RUE_DEVICE=<index>|0x<pci id>|<name substring> to use another device at your own risk",
           n ? listing.c_str() : " (none)");
  } else if (std::all_of(want.begin(), want.end(), [](unsigned char c) { return std::isdigit(c); })) {
    unsigned long idx = std::strtoul(want.c_str(), nullptr, 10);
    if (idx >= n) fail("RUE_DEVICE=%s: only %u Vulkan devices; devices:%s", want.c_str(), n, listing.c_str());
    pick = static_cast<int>(idx);
  } else if (want.size() > 2 && want[0] == '0' && (want[1] == 'x' || want[1] == 'X')) {
    unsigned long id = std::strtoul(want.c_str(), nullptr, 16);
    for (uint32_t i = 0; i < n && pick < 0; ++i)
      if (devs[i].props.deviceID == id) pick = static_cast<int>(i);
    if (pick < 0) fail("RUE_DEVICE=%s: no device with that PCI device id; devices:%s", want.c_str(), listing.c_str());
  } else {
    std::string w = lower(want);
    for (uint32_t i = 0; i < n && pick < 0; ++i)
      if (lower(devs[i].props.deviceName).find(w) != std::string::npos) pick = static_cast<int>(i);
    if (pick < 0) fail("RUE_DEVICE=%s: no device name contains that; devices:%s", want.c_str(), listing.c_str());
  }
  phys_ = devs[static_cast<size_t>(pick)].pd;
  info_.physical_index = static_cast<uint32_t>(pick);
  {
    const VkPhysicalDeviceProperties& pp = devs[static_cast<size_t>(pick)].props;
    info_.family = classify_gpu(pp.vendorID, pp.deviceID, pp.deviceName);
    if (info_.family == GpuFamily::Unknown)
      RUE_WARN("device '%s' (vendor 0x%04x, device 0x%04x) is not an RDNA3 desktop card (Navi 31 / 32 / 33): the engine is written and tested for those only; "
               "it may refuse to start, run slowly or give wrong results",
               pp.deviceName, pp.vendorID, pp.deviceID);
  }
  RUE_DEBUG("vulkan devices:%s\n  using [%d]", listing.c_str(), pick);
}

void Context::check_and_create_device(const Options& opts) {
  // ---- what the device has ----
  uint32_t ne = 0;
  vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ne, nullptr);
  std::vector<VkExtensionProperties> ext(ne);
  vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ne, ext.data());
  auto has_ext = [&](const char* name) {
    for (auto& e : ext)
      if (!std::strcmp(e.extensionName, name)) return true;
    return false;
  };
  const bool ext_budget = has_ext(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
  const bool ext_coop = opts.cooperative_matrix && has_ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
  const bool ext_calib = env_flag("RUE_CALIB_TS") && has_ext(VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);   // measuring only
  const bool ext_dcm = opts.device_coherent && has_ext(VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME);
  VkPhysicalDeviceCoherentMemoryFeaturesAMD fdcm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD};

  VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  f2.pNext = &f11;
  f11.pNext = &f12;
  f12.pNext = &f13;
  f13.pNext = ext_coop ? static_cast<void*>(&fcm) : nullptr;
  if (ext_dcm) {
    fdcm.pNext = f13.pNext;
    f13.pNext = &fdcm;
  }
  VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  VkPhysicalDeviceVulkan11Properties p11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
  VkPhysicalDeviceVulkan12Properties p12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
  VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
  p2.pNext = &p11;
  p11.pNext = &p12;
  p12.pNext = &p13;
  VkPhysicalDeviceShaderCorePropertiesAMD pcore{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD};
  if (has_ext(VK_AMD_SHADER_CORE_PROPERTIES_EXTENSION_NAME)) p13.pNext = &pcore;
  vkGetPhysicalDeviceProperties2(phys_, &p2);
  const VkPhysicalDeviceProperties& pr = p2.properties;
  // Features only exist in the structs when the device is Vulkan 1.2/1.3 capable; on older drivers the query fills nothing
  // sensible, which the version check below reports first.
  vkGetPhysicalDeviceFeatures2(phys_, &f2);

  uint32_t nq = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(phys_, &nq, nullptr);
  std::vector<VkQueueFamilyProperties> qf(nq);
  vkGetPhysicalDeviceQueueFamilyProperties(phys_, &nq, qf.data());
  uint32_t qfi = UINT32_MAX;
  for (uint32_t i = 0; i < nq; ++i)
    if ((qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
      qfi = i;
      break;
    }

  // ---- what the engine needs: collect every missing item ----
  std::vector<std::string> missing;
  auto need = [&](bool ok, const std::string& what) {
    if (!ok) missing.push_back(what);
  };
  need(pr.apiVersion >= VK_API_VERSION_1_3, strf("Vulkan 1.3 (device reports %s)", version_str(pr.apiVersion).c_str()));
  const bool v13 = pr.apiVersion >= VK_API_VERSION_1_3;
  need(qfi != UINT32_MAX, "a graphics+compute queue family");
  if (v13) {
    need(f12.bufferDeviceAddress, "bufferDeviceAddress");
    need(f13.subgroupSizeControl, "subgroupSizeControl");
    need(f13.computeFullSubgroups, "computeFullSubgroups");
    need(f12.shaderInt8, "shaderInt8");
    need(f2.features.shaderInt16, "shaderInt16");
    need(f2.features.shaderInt64, "shaderInt64");
    need(f12.shaderFloat16, "shaderFloat16");
    need(f12.storageBuffer8BitAccess, "storageBuffer8BitAccess (8-bit storage)");
    need(f12.uniformAndStorageBuffer8BitAccess, "uniformAndStorageBuffer8BitAccess (8-bit storage)");
    need(f11.storageBuffer16BitAccess, "storageBuffer16BitAccess (16-bit storage)");
    need(f11.uniformAndStorageBuffer16BitAccess, "uniformAndStorageBuffer16BitAccess (16-bit storage)");
    need(f13.shaderIntegerDotProduct, "shaderIntegerDotProduct");
    need(f13.synchronization2, "synchronization2");
    need(f12.scalarBlockLayout, "scalarBlockLayout");
    need(f12.shaderSubgroupExtendedTypes, "shaderSubgroupExtendedTypes");
    need(pr.limits.maxPushConstantsSize >= kPushConstantBytes, strf("maxPushConstantsSize >= %u (device: %u)", kPushConstantBytes, pr.limits.maxPushConstantsSize));
    need(p13.minSubgroupSize <= 32 && p13.maxSubgroupSize >= 32,
         strf("subgroup size 32 selectable (device range %u..%u)", p13.minSubgroupSize, p13.maxSubgroupSize));
    const VkSubgroupFeatureFlags ops_need = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                                            VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    need((p11.subgroupSupportedOperations & ops_need) == ops_need, "subgroup operations basic+vote+arithmetic+ballot+shuffle in compute shaders");
    need((p11.subgroupSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0, "subgroup operations in the compute stage");
  }
  if (qfi != UINT32_MAX) need(qf[qfi].timestampValidBits > 0, "timestamp queries on the graphics+compute queue (timestampValidBits)");
  need(pr.limits.timestampComputeAndGraphics, "timestampComputeAndGraphics");
  if (!missing.empty()) {
    std::string msg = strf("device '%s' (Vulkan %s, driver %s) lacks what the engine needs:", pr.deviceName, version_str(pr.apiVersion).c_str(),
                           v13 ? p12.driverName : "?");
    for (auto& m : missing) msg += "\n  - " + m;
    throw Error(msg);
  }

  // ---- create the device with exactly those features (+ optional ones that exist) ----
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR ecm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  ecm.cooperativeMatrix = ext_coop && fcm.cooperativeMatrix ? VK_TRUE : VK_FALSE;
  VkPhysicalDeviceVulkan13Features e13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  e13.subgroupSizeControl = e13.computeFullSubgroups = e13.shaderIntegerDotProduct = e13.synchronization2 = VK_TRUE;
  e13.maintenance4 = f13.maintenance4;   // optional
  VkPhysicalDeviceVulkan12Features e12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  e12.bufferDeviceAddress = e12.shaderInt8 = e12.shaderFloat16 = e12.storageBuffer8BitAccess = e12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
  e12.scalarBlockLayout = e12.shaderSubgroupExtendedTypes = VK_TRUE;
  e12.timelineSemaphore = f12.timelineSemaphore;
  VkPhysicalDeviceVulkan11Features e11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  e11.storageBuffer16BitAccess = e11.uniformAndStorageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 e2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  e2.features.shaderInt16 = e2.features.shaderInt64 = VK_TRUE;
  e2.features.shaderFloat64 = f2.features.shaderFloat64;   // optional: the nc_attn_* kernels compute expf bit-exactly in fp64
  e2.pNext = &e11;
  e11.pNext = &e12;
  e12.pNext = &e13;
  e13.pNext = ecm.cooperativeMatrix ? static_cast<void*>(&ecm) : nullptr;
  VkPhysicalDeviceCoherentMemoryFeaturesAMD edcm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD};
  const bool dcm = ext_dcm && fdcm.deviceCoherentMemory;
  if (dcm) {
    edcm.deviceCoherentMemory = VK_TRUE;
    edcm.pNext = e13.pNext;
    e13.pNext = &edcm;
  }

  std::vector<const char*> dev_exts;
  if (ext_budget) dev_exts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
  if (ecm.cooperativeMatrix) dev_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
  if (ext_calib) dev_exts.push_back(VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
  if (dcm) dev_exts.push_back(VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME);

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qcis[2]{{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}, {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}};
  qcis[0].queueFamilyIndex = qfi;
  qcis[0].queueCount = 1;
  qcis[0].pQueuePriorities = &prio;
  uint32_t nqci = 1;
  if (opts.copy_queue) {   // transfer-only family first, then a compute family other than the main one
    for (int pass = 0; pass < 2 && copy_family_ == UINT32_MAX; ++pass)
      for (uint32_t i = 0; i < nq; ++i) {
        if (i == qfi || qf[i].queueCount == 0) continue;
        const bool xfer_only = !(qf[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) && (qf[i].queueFlags & VK_QUEUE_TRANSFER_BIT);
        const bool compute = (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
        if ((pass == 0 && xfer_only) || (pass == 1 && compute)) {
          copy_family_ = i;
          break;
        }
      }
    if (copy_family_ != UINT32_MAX) {
      qcis[1].queueFamilyIndex = copy_family_;
      qcis[1].queueCount = 1;
      qcis[1].pQueuePriorities = &prio;
      nqci = 2;
    }
  }
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.pNext = &e2;
  dci.queueCreateInfoCount = nqci;
  dci.pQueueCreateInfos = qcis;
  dci.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
  dci.ppEnabledExtensionNames = dev_exts.data();
  RUE_VK(vkCreateDevice(phys_, &dci, nullptr, &dev_));
  vkGetDeviceQueue(dev_, qfi, 0, &queue_);
  if (copy_family_ != UINT32_MAX) vkGetDeviceQueue(dev_, copy_family_, 0, &copy_queue_);
  if (ext_calib) fn_calibrated_ = reinterpret_cast<void*>(vkGetDeviceProcAddr(dev_, "vkGetCalibratedTimestampsEXT"));

  // ---- fill DeviceInfo ----
  info_.name = pr.deviceName;
  info_.compute_units = pcore.shaderEngineCount * pcore.shaderArraysPerEngineCount * pcore.computeUnitsPerShaderArray;
  info_.vram_limit = vram_limit_bytes();
  info_.driver_name = p12.driverName;
  info_.driver_info = p12.driverInfo;
  info_.vendor_id = pr.vendorID;
  info_.device_id = pr.deviceID;
  info_.api_version = pr.apiVersion;
  info_.driver_version = pr.driverVersion;
  info_.type = pr.deviceType;
  info_.queue_family = qfi;
  info_.queue_flags = qf[qfi].queueFlags;
  info_.queue_family_count = nq;
  info_.timestamp_valid_bits = qf[qfi].timestampValidBits;
  info_.timestamp_period_ns = pr.limits.timestampPeriod;
  info_.subgroup_default = p11.subgroupSize;
  info_.subgroup_min = p13.minSubgroupSize;
  info_.subgroup_max = p13.maxSubgroupSize;
  info_.subgroup_ops = p11.subgroupSupportedOperations;
  info_.max_push_constants = pr.limits.maxPushConstantsSize;
  info_.max_buffer_size = p13.maxBufferSize;
  VkPhysicalDeviceMaintenance3Properties m3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
  VkPhysicalDeviceProperties2 pm3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  pm3.pNext = &m3;
  vkGetPhysicalDeviceProperties2(phys_, &pm3);
  info_.max_alloc_size = m3.maxMemoryAllocationSize;
  for (int i = 0; i < 3; ++i) {
    info_.max_workgroup_size[i] = pr.limits.maxComputeWorkGroupSize[i];
    info_.max_workgroup_count[i] = pr.limits.maxComputeWorkGroupCount[i];
  }
  info_.max_workgroup_invocations = pr.limits.maxComputeWorkGroupInvocations;
  info_.max_shared_memory = pr.limits.maxComputeSharedMemorySize;
  info_.dot8_signed_accelerated = p13.integerDotProduct4x8BitPackedSignedAccelerated;
  info_.memory_budget_ext = ext_budget;
  info_.device_coherent = dcm;
  info_.coop_matrix = ecm.cooperativeMatrix == VK_TRUE;
  if (info_.coop_matrix) {
    auto fn = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
        vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    if (fn) {
      uint32_t cn = 0;
      fn(phys_, &cn, nullptr);
      std::vector<VkCooperativeMatrixPropertiesKHR> cp(cn, VkCooperativeMatrixPropertiesKHR{VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
      fn(phys_, &cn, cp.data());
      for (auto& c : cp) {
        CoopMatrixProps x;
        x.m = c.MSize; x.n = c.NSize; x.k = c.KSize;
        x.a = c.AType; x.b = c.BType; x.c = c.CType; x.result = c.ResultType;
        x.saturating = c.saturatingAccumulation == VK_TRUE;
        x.scope = c.scope;
        info_.coop_props.push_back(x);
      }
    }
  }

  // ---- shared objects ----
  VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, kPushConstantBytes};
  VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pli.pushConstantRangeCount = 1;
  pli.pPushConstantRanges = &pcr;
  RUE_VK(vkCreatePipelineLayout(dev_, &pli, nullptr, &layout_));

  std::vector<char> cache_data;
  std::string cache_file = opts.pipeline_cache_file.empty() ? env_str("RUE_PIPELINE_CACHE") : opts.pipeline_cache_file;
  if (!cache_file.empty()) {
    std::ifstream f(cache_file, std::ios::binary);
    if (f) cache_data.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  }
  VkPipelineCacheCreateInfo pci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
  pci.initialDataSize = cache_data.size();
  pci.pInitialData = cache_data.empty() ? nullptr : cache_data.data();
  RUE_VK(vkCreatePipelineCache(dev_, &pci, nullptr, &driver_cache_));

  VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cpi.queueFamilyIndex = qfi;
  RUE_VK(vkCreateCommandPool(dev_, &cpi, nullptr, &oneshot_pool_));
  VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  RUE_VK(vkCreateFence(dev_, &fi, nullptr, &oneshot_fence_));

  query_memory();
}

bool Context::calibrated_now(double* host_s, double* dev_us, double* deviation_us, int tries) const {
  auto fn = reinterpret_cast<PFN_vkGetCalibratedTimestampsEXT>(fn_calibrated_);
  if (!fn) return false;
  VkCalibratedTimestampInfoEXT inf[2] = {{VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT, nullptr, VK_TIME_DOMAIN_DEVICE_EXT},
                                         {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT, nullptr, VK_TIME_DOMAIN_CLOCK_MONOTONIC_EXT}};
  uint64_t best_dev = 0, best_host = 0, best_dev_ns = UINT64_MAX;
  for (int i = 0; i < tries; ++i) {
    uint64_t ts[2] = {0, 0}, dv = 0;
    if (fn(dev_, 2, inf, ts, &dv) != VK_SUCCESS) return false;
    if (dv < best_dev_ns) {
      best_dev_ns = dv;
      best_dev = ts[0];
      best_host = ts[1];
    }
  }
  const uint32_t bits = info_.timestamp_valid_bits;
  const uint64_t x = bits < 64 ? (best_dev & ((1ull << bits) - 1)) : best_dev;
  *dev_us = static_cast<double>(x) * info_.timestamp_period_ns / 1000.0;
  *host_s = static_cast<double>(best_host) * 1e-9;
  if (deviation_us) *deviation_us = static_cast<double>(best_dev_ns) / 1000.0;
  return true;
}

void Context::query_memory() {
  vkGetPhysicalDeviceMemoryProperties(phys_, &mem_props_);
  allocated_.assign(mem_props_.memoryHeapCount, 0);
  info_.heaps.clear();
  info_.types.clear();
  uint64_t max_local = 0;
  for (uint32_t i = 0; i < mem_props_.memoryHeapCount; ++i) {
    HeapInfo h;
    h.index = i;
    h.size = mem_props_.memoryHeaps[i].size;
    h.device_local = (mem_props_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
    if (h.device_local) max_local = std::max<uint64_t>(max_local, h.size);
    info_.heaps.push_back(h);
  }
  for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
    MemoryTypeInfo t;
    t.index = i;
    t.heap = mem_props_.memoryTypes[i].heapIndex;
    t.flags = mem_props_.memoryTypes[i].propertyFlags;
    t.usable = (t.flags & ~kUsableMemBits) == 0;
    info_.types.push_back(t);
  }
  auto first = [&](auto pred) -> uint32_t {
    for (auto& t : info_.types)
      if (t.usable && pred(t)) return t.index;
    return UINT32_MAX;
  };
  const VkMemoryPropertyFlags DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, HV = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                              HC = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, CA = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
  info_.type_device_local = first([&](const MemoryTypeInfo& t) { return (t.flags & DL) && !(t.flags & HV); });
  info_.type_device_mapped = first([&](const MemoryTypeInfo& t) { return (t.flags & (DL | HV | HC)) == (DL | HV | HC); });
  info_.type_host_cached = first([&](const MemoryTypeInfo& t) { return (t.flags & (HV | HC | CA)) == (HV | HC | CA) && !(t.flags & DL); });
  info_.type_host_coherent = first([&](const MemoryTypeInfo& t) { return (t.flags & (HV | HC)) == (HV | HC) && !(t.flags & DL) && !(t.flags & CA); });
  if (info_.type_host_coherent == UINT32_MAX) info_.type_host_coherent = info_.type_host_cached;
  if (info_.device_coherent) {
    const VkMemoryPropertyFlags M = HV | HC | CA | VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;
    for (auto& t : info_.types)
      if ((t.flags & M) == M && !(t.flags & DL)) {
        info_.type_host_mail = t.index;
        break;
      }
  }
  info_.full_bar = false;
  if (info_.type_device_mapped != UINT32_MAX) {
    uint64_t hs = info_.heaps[info_.types[info_.type_device_mapped].heap].size;
    info_.full_bar = max_local > 0 && hs >= max_local - max_local / 10;
  }
}

bool Context::direct_map_available() const {
  return !no_direct_map_ && info_.type_device_mapped != UINT32_MAX && info_.full_bar;
}

uint32_t Context::find_memory_type(uint32_t type_bits, MemClass cls) const {
  const VkMemoryPropertyFlags DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, HV = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                              HC = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, CA = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
  if (cls == MemClass::HostMail)
    return info_.type_host_mail != UINT32_MAX && (type_bits & (1u << info_.type_host_mail)) ? info_.type_host_mail : UINT32_MAX;
  auto ok = [&](const MemoryTypeInfo& t) {
    if (!t.usable || !(type_bits & (1u << t.index))) return false;
    switch (cls) {
      case MemClass::DeviceLocal: return (t.flags & DL) && !(t.flags & HV);
      case MemClass::DeviceMapped: return direct_map_available() && (t.flags & (DL | HV | HC)) == (DL | HV | HC) &&
                                          info_.heaps[t.heap].size >= info_.heaps[info_.types[info_.type_device_mapped].heap].size;
      case MemClass::HostCached: return (t.flags & (HV | HC | CA)) == (HV | HC | CA) && !(t.flags & DL);
      case MemClass::HostCoherent: return (t.flags & (HV | HC)) == (HV | HC) && !(t.flags & DL) && !(t.flags & CA);
      case MemClass::HostMail: return false;
    }
    return false;
  };
  for (auto& t : info_.types)
    if (ok(t)) return t.index;
  if (cls == MemClass::HostCoherent) return find_memory_type(type_bits, MemClass::HostCached);
  if (cls == MemClass::DeviceLocal) {   // fall back to any device-local type (e.g. integrated GPUs)
    for (auto& t : info_.types)
      if (t.usable && (type_bits & (1u << t.index)) && (t.flags & DL)) return t.index;
  }
  return UINT32_MAX;
}

std::vector<HeapInfo> Context::heap_budgets() const {
  std::vector<HeapInfo> out = info_.heaps;
  VkPhysicalDeviceMemoryBudgetPropertiesEXT mb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
  VkPhysicalDeviceMemoryProperties2 mp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
  if (info_.memory_budget_ext) mp.pNext = &mb;
  vkGetPhysicalDeviceMemoryProperties2(phys_, &mp);
  const uint64_t limit = vram_limit_bytes();
  for (auto& h : out) {
    if (info_.memory_budget_ext) {
      h.budget = mb.heapBudget[h.index];
      h.usage = mb.heapUsage[h.index];
    } else {
      h.usage = static_cast<uint64_t>(std::max<int64_t>(0, allocated_[h.index]));
      h.budget = h.size;
    }
    if (limit && h.device_local && h.size >= limit) {   // the big device-local heap (not the small BAR window of a card without resizable BAR)
      h.size = limit;
      h.budget = std::min(h.budget, limit);
    }
  }
  return out;
}

uint64_t Context::vram_limit_bytes() {
  const long mib = env_long("RUE_VRAM_LIMIT_MIB", 0);
  return mib > 0 ? static_cast<uint64_t>(mib) << 20 : 0;
}

uint64_t Context::default_reserve() {
  long mib = env_long("RUE_VRAM_RESERVE_MIB", 512);
  return static_cast<uint64_t>(mib < 0 ? 0 : mib) << 20;
}

uint64_t Context::device_memory_available(uint64_t reserve) const {
  uint32_t t = info_.type_device_local != UINT32_MAX ? info_.type_device_local : info_.type_device_mapped;
  if (t == UINT32_MAX) return UINT64_MAX;
  HeapInfo h = heap_budgets()[info_.types[t].heap];
  uint64_t used = std::max(h.usage, static_cast<uint64_t>(std::max<int64_t>(0, allocated_[h.index])));
  if (h.budget <= used + reserve) return 0;
  return h.budget - used - reserve;
}

void Context::note_alloc(uint32_t heap, int64_t delta) {
  if (heap < allocated_.size()) allocated_[heap] += delta;
}
uint64_t Context::allocated_bytes(uint32_t heap) const {
  return heap < allocated_.size() ? static_cast<uint64_t>(std::max<int64_t>(0, allocated_[heap])) : 0;
}

void Context::one_shot(const std::function<void(VkCommandBuffer)>& record) {
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = oneshot_pool_;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  VkCommandBuffer cb;
  RUE_VK(vkAllocateCommandBuffers(dev_, &ai, &cb));
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  try {
    RUE_VK(vkBeginCommandBuffer(cb, &bi));
    record(cb);
    RUE_VK(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    RUE_VK(vkResetFences(dev_, 1, &oneshot_fence_));
    RUE_VK(vkQueueSubmit(queue_, 1, &si, oneshot_fence_));
    RUE_VK(vkWaitForFences(dev_, 1, &oneshot_fence_, VK_TRUE, 120ull * 1000000000ull));
  } catch (...) {
    vkFreeCommandBuffers(dev_, oneshot_pool_, 1, &cb);
    throw;
  }
  vkFreeCommandBuffers(dev_, oneshot_pool_, 1, &cb);
}

HostBuffer& Context::staging(size_t min_bytes) {
  if (!staging_ || staging_->size() < min_bytes) {
    staging_.reset();
    staging_ = std::make_unique<HostBuffer>(*this, std::max<size_t>(min_bytes, 32u << 20), HostBuffer::Use::Both, "staging");
  }
  return *staging_;
}

void Context::staged_write(VkBuffer dst, uint64_t dst_offset, const void* src, size_t bytes) {
  HostBuffer& st = staging(std::min<size_t>(bytes, 32u << 20));
  const size_t chunk = st.size();
  const uint8_t* p = static_cast<const uint8_t*>(src);
  for (size_t done = 0; done < bytes; done += chunk) {
    size_t n = std::min(chunk, bytes - done);
    std::memcpy(st.data(), p + done, n);
    VkBuffer sb = st.buffer();
    one_shot([&](VkCommandBuffer cb) {
      VkBufferCopy c{0, dst_offset + done, n};
      vkCmdCopyBuffer(cb, sb, dst, 1, &c);
    });
  }
}

void Context::staged_read(VkBuffer src, uint64_t src_offset, void* dst, size_t bytes) {
  HostBuffer& st = staging(std::min<size_t>(bytes, 32u << 20));
  const size_t chunk = st.size();
  uint8_t* p = static_cast<uint8_t*>(dst);
  for (size_t done = 0; done < bytes; done += chunk) {
    size_t n = std::min(chunk, bytes - done);
    VkBuffer sb = st.buffer();
    one_shot([&](VkCommandBuffer cb) {
      VkBufferCopy c{src_offset + done, 0, n};
      vkCmdCopyBuffer(cb, src, sb, 1, &c);
    });
    std::memcpy(p + done, st.data(), n);
  }
}

void Context::copy_buffer(VkBuffer src, uint64_t src_offset, VkBuffer dst, uint64_t dst_offset, size_t bytes) {
  one_shot([&](VkCommandBuffer cb) {
    VkBufferCopy c{src_offset, dst_offset, bytes};
    vkCmdCopyBuffer(cb, src, dst, 1, &c);
  });
}

namespace {
std::string flags_str(VkMemoryPropertyFlags f) {
  std::string s;
  auto add = [&](VkMemoryPropertyFlags bit, const char* n) {
    if (f & bit) s += (s.empty() ? "" : "|") + std::string(n);
  };
  add(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, "DEVICE_LOCAL");
  add(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, "HOST_VISIBLE");
  add(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, "HOST_COHERENT");
  add(VK_MEMORY_PROPERTY_HOST_CACHED_BIT, "HOST_CACHED");
  add(VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT, "LAZY");
  add(VK_MEMORY_PROPERTY_PROTECTED_BIT, "PROTECTED");
  if (f & 0x40) s += (s.empty() ? "" : "|") + std::string("AMD_DEVICE_COHERENT");
  if (f & 0x80) s += (s.empty() ? "" : "|") + std::string("AMD_DEVICE_UNCACHED");
  return s.empty() ? "(none)" : s;
}
const char* comp_name(VkComponentTypeKHR t) {
  switch (t) {
    case VK_COMPONENT_TYPE_FLOAT16_KHR: return "f16";
    case VK_COMPONENT_TYPE_FLOAT32_KHR: return "f32";
    case VK_COMPONENT_TYPE_FLOAT64_KHR: return "f64";
    case VK_COMPONENT_TYPE_SINT8_KHR: return "i8";
    case VK_COMPONENT_TYPE_SINT16_KHR: return "i16";
    case VK_COMPONENT_TYPE_SINT32_KHR: return "i32";
    case VK_COMPONENT_TYPE_SINT64_KHR: return "i64";
    case VK_COMPONENT_TYPE_UINT8_KHR: return "u8";
    case VK_COMPONENT_TYPE_UINT16_KHR: return "u16";
    case VK_COMPONENT_TYPE_UINT32_KHR: return "u32";
    case VK_COMPONENT_TYPE_UINT64_KHR: return "u64";
    default: return "?";
  }
}
}  // namespace

std::string Context::describe() const {
  std::ostringstream o;
  const DeviceInfo& d = info_;
  o << strf("device [%u]: %s\n", d.physical_index, d.name.c_str());
  o << strf("  vendor 0x%04x device 0x%04x, Vulkan %s, driver %s \"%s\" (version 0x%x)\n", d.vendor_id, d.device_id,
            version_str(d.api_version).c_str(), d.driver_name.c_str(), d.driver_info.c_str(), d.driver_version);
  o << strf("  card: %s%s%s; compute units reported by the driver (shader engines x arrays x units of the emptiest array, a lower bound on a cut-down chip; information only): %u%s; VRAM limit (RUE_VRAM_LIMIT_MIB): %s\n", gpu_family_name(d.family),
            d.family == GpuFamily::Unknown ? "" : " = ", gpu_family_boards(d.family), d.compute_units, d.compute_units ? "" : " (not reported)",
            d.vram_limit ? strf("%llu MiB", static_cast<unsigned long long>(d.vram_limit >> 20)).c_str() : "none");
  o << strf("  queue family %u of %u: flags 0x%x, timestamps %u bits, period %.2f ns\n", d.queue_family, d.queue_family_count,
            static_cast<unsigned>(d.queue_flags), d.timestamp_valid_bits, d.timestamp_period_ns);
  if (copy_family_ != UINT32_MAX) o << strf("  copy queue: family %u\n", copy_family_);
  o << "  required features present and enabled: Vulkan 1.3, bufferDeviceAddress, subgroupSizeControl, computeFullSubgroups,\n"
       "    shaderInt8/Int16/Int64, shaderFloat16, 8-bit and 16-bit storage, shaderIntegerDotProduct, synchronization2,\n"
       "    scalarBlockLayout, shaderSubgroupExtendedTypes, timestamp queries\n";
  o << strf("  subgroup size: default %u, selectable %u..%u; operations 0x%x\n", d.subgroup_default, d.subgroup_min, d.subgroup_max,
            static_cast<unsigned>(d.subgroup_ops));
  o << strf("  integer dot product 4x8 signed packed accelerated: %s\n", d.dot8_signed_accelerated ? "yes" : "no");
  o << strf("  limits: push constants %u B, workgroup %u x %u x %u (max %u invocations), groups %u x %u x %u, shared memory %u B,\n"
            "          max buffer %llu MiB, max allocation %llu MiB\n",
            d.max_push_constants, d.max_workgroup_size[0], d.max_workgroup_size[1], d.max_workgroup_size[2], d.max_workgroup_invocations,
            d.max_workgroup_count[0], d.max_workgroup_count[1], d.max_workgroup_count[2], d.max_shared_memory,
            static_cast<unsigned long long>(d.max_buffer_size >> 20), static_cast<unsigned long long>(d.max_alloc_size >> 20));
  o << strf("  VK_EXT_memory_budget: %s\n", d.memory_budget_ext ? "yes" : "no");
  o << strf("  VK_KHR_cooperative_matrix (optional): %s\n", d.coop_matrix ? "enabled" : "not available");
  for (auto& c : d.coop_props)
    o << strf("    coop %ux%ux%u A=%s B=%s C=%s R=%s scope=%d%s\n", c.m, c.n, c.k, comp_name(c.a), comp_name(c.b), comp_name(c.c),
              comp_name(c.result), static_cast<int>(c.scope), c.saturating ? " sat" : "");
  auto hb = heap_budgets();
  for (auto& h : hb)
    o << strf("  heap %u: %7.2f GiB%s  budget %7.2f GiB  usage %7.2f GiB\n", h.index, h.size / 1073741824.0, h.device_local ? " device-local" : "            ",
              h.budget / 1073741824.0, h.usage / 1073741824.0);
  for (auto& t : d.types)
    o << strf("  type %2u heap %u  %s%s\n", t.index, t.heap, flags_str(t.flags).c_str(), t.usable ? "" : "   (not used by the engine)");
  auto ti = [&](uint32_t i) { return i == UINT32_MAX ? std::string("none") : strf("type %u", i); };
  o << strf("  policy: device-local %s, device-mapped (BAR) %s, host-cached %s, host-coherent %s; full-size BAR: %s; direct mapping used: %s\n",
            ti(d.type_device_local).c_str(), ti(d.type_device_mapped).c_str(), ti(d.type_host_cached).c_str(), ti(d.type_host_coherent).c_str(),
            d.full_bar ? "yes" : "no", direct_map_available() ? "yes" : (no_direct_map_ ? "disabled by RUE_NO_DIRECT_MAP" : "no"));
  return o.str();
}

}  // namespace rue::vk
