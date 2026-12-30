import torch
import torch.nn as nn


class Flatten(nn.Module):
    def forward(self, x): return x.view(x.size(0), x.size(1))

class Resblock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.model = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(True),
            nn.Conv2d(in_channels, in_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(True),
            nn.Conv2d(in_channels, in_channels, 1, bias=False)
        )

    def forward(self, x):
        return x + self.model(x)


class Encoder(nn.Module):
    def __init__(self, output_channel, psnr):
        super(Encoder, self).__init__()
        self.output_channel = output_channel
        self.psnr = psnr
        self.prep = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False),
            Resblock(64)
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False),
            Resblock(128)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False),
            Resblock(256)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            Resblock(512)
        )
        self.layer4 = nn.Sequential(
            nn.Conv2d(512, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        # self.linear = nn.Sequential(
        #     nn.Linear(2048, 1024),
        #     nn.ReLU()
        # )
    def forward(self, x0):
        x = self.prep(x0)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        # x = torch.reshape(x, (x.size()[0], 128 * 4 * 4))
        # x = self.linear(x)

        return x


class Classifier(nn.Module):
    def __init__(self, psnr):
        super(Classifier, self).__init__()
        self.psnr = psnr
        # self.fc = nn.Sequential(
        #     nn.Linear(1024, 1024),
        #     nn.Tanh()
        # )
        self.decoder1 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            Resblock(128),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            Resblock(256)
        )
        self.decoder2 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            Resblock(128),
            nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        self.classifier1 = nn.Sequential(
            nn.AdaptiveMaxPool2d(1),
            Flatten()
        )
        self.classifier2 = nn.Sequential(
            nn.Linear(64, 10),
        )

    def forward(self, x):
        # x = self.fc(x)
        # x = torch.reshape(x, (-1, 64, 4, 4))
        x = self.decoder1(x)
        x = self.decoder2(x)
        x = self.classifier1(x)
        output = self.classifier2(x)
        return output
