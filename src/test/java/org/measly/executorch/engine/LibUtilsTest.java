package org.measly.executorch.engine;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.measly.executorch.TestSupport;

class LibUtilsTest {

    @Test
    void platformResolvesLinuxX8664() {
        String os = System.getProperty("os.name");
        String arch = System.getProperty("os.arch");
        try {
            System.setProperty("os.name", "Linux");
            System.setProperty("os.arch", "amd64");
            assertEquals("linux-x86_64", LibUtils.platform());
        } finally {
            System.setProperty("os.name", os);
            System.setProperty("os.arch", arch);
        }
    }

    @Test
    void platformResolvesLinuxAarch64() {
        String os = System.getProperty("os.name");
        String arch = System.getProperty("os.arch");
        try {
            System.setProperty("os.name", "Linux");
            System.setProperty("os.arch", "aarch64");
            assertEquals("linux-aarch64", LibUtils.platform());
        } finally {
            System.setProperty("os.name", os);
            System.setProperty("os.arch", arch);
        }
    }

    @Test
    void platformRejectsUnsupportedArch() {
        String arch = System.getProperty("os.arch");
        try {
            System.setProperty("os.arch", "sparc");
            assertThrows(UnsupportedOperationException.class, LibUtils::platform);
        } finally {
            System.setProperty("os.arch", arch);
        }
    }

    @Test
    void platformResolvesWindowsX8664() {
        String os = System.getProperty("os.name");
        String arch = System.getProperty("os.arch");
        try {
            System.setProperty("os.name", "Windows 11");
            System.setProperty("os.arch", "amd64");
            assertEquals("windows-x86_64", LibUtils.platform());
        } finally {
            System.setProperty("os.name", os);
            System.setProperty("os.arch", arch);
        }
    }

    @Test
    void platformResolvesMacosArm64() {
        String os = System.getProperty("os.name");
        String arch = System.getProperty("os.arch");
        try {
            System.setProperty("os.name", "Mac OS X");
            System.setProperty("os.arch", "aarch64");
            assertEquals("macos-arm64", LibUtils.platform());
        } finally {
            System.setProperty("os.name", os);
            System.setProperty("os.arch", arch);
        }
    }

    // An Intel Mac, or an x86_64 JVM under Rosetta: there is no x86_64 macOS runtime row, so this must
    // be refused rather than resolved to a library that cannot exist.
    @Test
    void platformRejectsIntelMac() {
        String os = System.getProperty("os.name");
        String arch = System.getProperty("os.arch");
        try {
            System.setProperty("os.name", "Mac OS X");
            System.setProperty("os.arch", "x86_64");
            assertThrows(UnsupportedOperationException.class, LibUtils::platform);
        } finally {
            System.setProperty("os.name", os);
            System.setProperty("os.arch", arch);
        }
    }

    @Test
    void platformRejectsUnsupportedOs() {
        String os = System.getProperty("os.name");
        String arch = System.getProperty("os.arch");
        try {
            System.setProperty("os.name", "FreeBSD");
            System.setProperty("os.arch", "amd64");
            assertThrows(UnsupportedOperationException.class, LibUtils::platform);
        } finally {
            System.setProperty("os.name", os);
            System.setProperty("os.arch", arch);
        }
    }

    @Test
    void libNameIsPlatformSpecific() {
        assertEquals("libexecutorch_djl.so", LibUtils.libName("linux-x86_64"));
        assertEquals("libexecutorch_djl.so", LibUtils.libName("linux-aarch64"));
        assertEquals("executorch_djl.dll", LibUtils.libName("windows-x86_64"));
        assertEquals("libexecutorch_djl.dylib", LibUtils.libName("macos-arm64"));
    }

    // Asserts the OS branch is actually taken. Checking only the leaf name would pass on either branch
    // and prove nothing, so compare the two roots against each other: they must differ, and both must be
    // absolute (System.load requires an absolute path).
    @Test
    void cacheRootBranchesOnOs() {
        String os = System.getProperty("os.name");
        try {
            System.setProperty("os.name", "Windows 11");
            Path windows = LibUtils.cacheRoot();
            System.setProperty("os.name", "Linux");
            Path linux = LibUtils.cacheRoot();
            System.setProperty("os.name", "Mac OS X");
            Path mac = LibUtils.cacheRoot();

            assertEquals("executorch-djl", windows.getFileName().toString());
            assertEquals("executorch-djl", linux.getFileName().toString());
            assertNotEquals(windows, linux, "cache root must differ per OS");
            assertTrue(windows.isAbsolute(), "windows cache root must be absolute: " + windows);
            assertTrue(linux.isAbsolute(), "linux cache root must be absolute: " + linux);
            assertTrue(linux.toString().contains(".cache") || System.getenv("XDG_CACHE_HOME") != null,
                    "linux cache root should honour XDG_CACHE_HOME or fall back to ~/.cache: " + linux);
            assertEquals("executorch-djl", mac.getFileName().toString());
            assertTrue(mac.isAbsolute(), "mac cache root must be absolute: " + mac);
            if (System.getenv("XDG_CACHE_HOME") == null) {
                assertNotEquals(linux, mac, "mac cache root must differ from linux without XDG_CACHE_HOME");
                assertTrue(mac.toString().contains("Library/Caches") || mac.toString().contains("Library\\Caches"),
                        "mac cache root should fall back to ~/Library/Caches: " + mac);
            }
        } finally {
            System.setProperty("os.name", os);
        }
    }

    @Test
    void loadedPathIsRecordedAfterLoad() {
        TestSupport.assumeNativeLibraryAvailable();
        String path = LibUtils.loadedPath();
        assertNotNull(path, "loadedPath must be set once the library is loaded");
        assertTrue(
                path.endsWith(LibUtils.libName(LibUtils.platform())),
                "loadedPath must point at the platform's library file, got: " + path);
    }
}
